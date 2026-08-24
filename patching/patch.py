import gc
import json
import os
import tempfile
from typing import Dict, List

import torch
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from patching.default import (
    patch_first_k_layers as _patch_first_k_layers,
    patch_last_k_layers as _patch_last_k_layers,
)
from patching.utils import get_teacher_blocks

load_dotenv()


def _load_model_json(model_name_or_path: str, filename: str) -> dict:
    """
    Load a JSON file belonging to a model, from a local dir or the HF hub.

    Checkpoint directories nest one level below the model directory, so the
    parent directory is tried before falling back to the hub.
    """
    local_candidates = [
        os.path.join(model_name_or_path, filename),
        os.path.join(os.path.dirname(model_name_or_path), filename),
    ]
    for candidate in local_candidates:
        if os.path.exists(candidate):
            with open(candidate) as f:
                return json.load(f)

    hub_path = hf_hub_download(repo_id=model_name_or_path, filename=filename)
    with open(hub_path) as f:
        return json.load(f)


def _load_student_config_for_load(student_name_or_path: str) -> AutoConfig:
    """
    Build the student's ``AutoConfig``, repairing ``layer_types`` if it is stale.

    Some architectures (e.g. Qwen3) validate ``len(layer_types) ==
    num_hidden_layers``, but pruned student checkpoints can carry a truncated
    ``num_hidden_layers`` alongside the teacher's full ``layer_types``. The
    config is loaded as a raw dict, trimmed, and re-parsed so validation passes.
    """
    config_dict = _load_model_json(student_name_or_path, "config.json")

    if "layer_types" in config_dict and "num_hidden_layers" in config_dict:
        num_layers = config_dict["num_hidden_layers"]
        if len(config_dict["layer_types"]) != num_layers:
            config_dict["layer_types"] = config_dict["layer_types"][:num_layers]

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w") as f:
            json.dump(config_dict, f)
        return AutoConfig.from_pretrained(tmpdir)


def _load_tokenizer(tokenizer_name_or_path: str) -> AutoTokenizer:
    """Load a tokenizer configured for causal-LM evaluation (left padding)."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    if getattr(tokenizer, "eos_token", None) and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _add_state_dict_delta(target, plus, minus, alpha: float = 1.0) -> None:
    """
    Add ``alpha * (plus - minus)`` onto ``target`` in place, over named parameters.

    Raises if any parameter could not be matched, since a partially applied
    delta silently produces a model that is neither the origin nor the target.
    """
    target_params = dict(target.named_parameters())
    plus_params = dict(plus.named_parameters())
    minus_params = dict(minus.named_parameters())

    skipped = []
    applied = 0
    for name, p_t in target_params.items():
        if name not in plus_params or name not in minus_params:
            skipped.append((name, "missing in plus/minus"))
            continue
        p_p = plus_params[name]
        p_m = minus_params[name]
        if p_t.shape != p_p.shape or p_t.shape != p_m.shape:
            skipped.append(
                (
                    name,
                    f"shape mismatch target={tuple(p_t.shape)} "
                    f"plus={tuple(p_p.shape)} minus={tuple(p_m.shape)}",
                )
            )
            continue
        p_t.data.add_(
            alpha * (p_p.data.to(p_t.data.dtype) - p_m.data.to(p_t.data.dtype))
        )
        applied += 1

    if skipped:
        preview = "; ".join(f"{name}: {reason}" for name, reason in skipped[:10])
        raise RuntimeError(
            f"[weight_delta] Refusing to continue: applied delta to {applied} params "
            f"but skipped {len(skipped)}. First issues: {preview}"
        )


def _add_layerwise_delta(target, plus, minus, index_triples) -> None:
    """
    Add ``plus - minus`` onto ``target`` in place, per layer.

    Args:
        index_triples: ``(target_layer_idx, plus_layer_idx, minus_layer_idx)`` tuples.
    """
    for t_idx, p_idx, m_idx in index_triples:
        for p_t, p_p, p_m in zip(
            target.model.layers[t_idx].parameters(),
            plus.model.layers[p_idx].parameters(),
            minus.model.layers[m_idx].parameters(),
        ):
            p_t.data.add_(p_p.data - p_m.data)


def _add_block_average_delta(
    target,
    plus,
    minus,
    target_to_block: Dict[int, List[int]],
) -> None:
    """
    Add each target layer's block-averaged teacher delta onto it in place.

    Args:
        target_to_block: Maps a student layer index to the teacher layer indices
            comprising its block. The delta is averaged over the block.
    """
    for t_idx, source_indices in target_to_block.items():
        if not source_indices:
            raise ValueError(f"Empty source block for target layer {t_idx}")

        target_params = list(target.model.layers[t_idx].parameters())
        plus_params = [
            list(plus.model.layers[src].parameters()) for src in source_indices
        ]
        minus_params = [
            list(minus.model.layers[src].parameters()) for src in source_indices
        ]

        for param_idx, p_t in enumerate(target_params):
            delta_sum = None
            for plus_layer, minus_layer in zip(plus_params, minus_params):
                delta = plus_layer[param_idx].data.to(p_t.data.dtype) - minus_layer[
                    param_idx
                ].data.to(p_t.data.dtype)
                delta_sum = delta if delta_sum is None else delta_sum + delta
            p_t.data.add_(delta_sum / len(source_indices))


def _apply_teacher_weight_delta(
    student,
    teacher,
    finetuned_teacher,
    student_config: dict,
    match_layers: str,
):
    """
    Shift student layers by the teacher's finetuning delta, then patch from the
    finetuned teacher.

    Returns the finetuned teacher, which replaces ``teacher`` for patching.
    """
    blocks = get_teacher_blocks(
        student_config["copied_teacher_layers"], teacher.config.num_hidden_layers
    )

    if match_layers == "average":
        _add_block_average_delta(
            target=student,
            plus=finetuned_teacher,
            minus=teacher,
            target_to_block=dict(enumerate(blocks)),
        )
    else:
        anchor = 0 if match_layers == "first" else -1
        _add_layerwise_delta(
            target=student,
            plus=finetuned_teacher,
            minus=teacher,
            index_triples=[
                (student_idx, block[anchor], block[anchor])
                for student_idx, block in enumerate(blocks)
            ],
        )

    return finetuned_teacher


def build_intermediate_model(
    teacher_name_or_path: str,
    student_name_or_path: str,
    num_layers_to_patch: int,
    patch_first_k_layers: bool,
    dtype: torch.dtype,
    tokenizer_name_or_path: str = None,
    weight_delta_teacher: bool = False,
    finetuned_teacher_name_or_path: str = None,
    weight_delta_student: bool = False,
    untrained_student_base_name_or_path: str = None,
    untrained_student_finetuned_name_or_path: str = None,
    weight_delta_alpha: float = 1.0,
    match_layers: str = "first",
):
    """
    Build an intermediate model by patching student layers with teacher blocks.

    Args:
        teacher_name_or_path: HF reference or local path for the teacher model.
        student_name_or_path: HF reference or local path for the student model.
        num_layers_to_patch: Number of student layers to patch.
        patch_first_k_layers: If True patch from the first layers, else the last.
        dtype: Data type for model weights.
        tokenizer_name_or_path: Tokenizer/template path for prompts and vLLM
            tokenizer files. Defaults to ``teacher_name_or_path``.
        weight_delta_teacher: If True, add the delta between the finetuned and
            base teacher onto the student layers, then patch from the finetuned
            teacher. Requires ``finetuned_teacher_name_or_path``.
        finetuned_teacher_name_or_path: The finetuned teacher.
        weight_delta_student: If True, transfer the distillation delta learned
            against the base teacher onto an untrained student pruned from the
            finetuned teacher:
            ``untrained_finetuned + alpha * (student - untrained_base)``.
            The result is patched normally from ``teacher_name_or_path``.
            Requires both ``untrained_student_*`` paths.
        untrained_student_base_name_or_path: Untrained student pruned from the
            base teacher.
        untrained_student_finetuned_name_or_path: Untrained student pruned from
            the finetuned teacher.
        weight_delta_alpha: Scale on the student delta. 1.0 transfers it fully.
        match_layers: How teacher deltas map onto student layers when
            ``weight_delta_teacher`` is set. Blocks come from
            ``copied_teacher_layers``: student ``i`` spans teacher layers
            ``[copied[i], copied[i+1])``, the last extending to the teacher's
            depth. One of:
            - ``"first"``: delta from each block's first teacher layer (the
              layer the student was initialized from).
            - ``"last"``: delta from each block's last teacher layer.
            - ``"average"``: mean delta across each block.

    Returns:
        ``(intermediate_model, tokenizer)``.
    """
    assert not (weight_delta_teacher and weight_delta_student), (
        "--weight_delta_teacher and --weight_delta_student are mutually exclusive"
    )
    assert match_layers in {"first", "last", "average"}, (
        "--match_layers must be one of: first, last, average"
    )
    if weight_delta_teacher:
        assert finetuned_teacher_name_or_path is not None, (
            "--finetuned_teacher_model_name_or_path is required when "
            "--weight_delta_teacher is set"
        )
    if weight_delta_student:
        assert (
            untrained_student_base_name_or_path is not None
            and untrained_student_finetuned_name_or_path is not None
        ), (
            "--untrained_student_base and --untrained_student_finetuned are "
            "required when --weight_delta_student is set"
        )

    tokenizer = _load_tokenizer(tokenizer_name_or_path or teacher_name_or_path)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_name_or_path, dtype=dtype)

    student_config_for_load = _load_student_config_for_load(student_name_or_path)
    student = AutoModelForCausalLM.from_pretrained(
        student_name_or_path, config=student_config_for_load, dtype=dtype
    )
    student_config = _load_model_json(student_name_or_path, "student_config.json")

    if weight_delta_teacher:
        finetuned_teacher = AutoModelForCausalLM.from_pretrained(
            finetuned_teacher_name_or_path, dtype=dtype
        )
        new_teacher = _apply_teacher_weight_delta(
            student=student,
            teacher=teacher,
            finetuned_teacher=finetuned_teacher,
            student_config=student_config,
            match_layers=match_layers,
        )
        del teacher
        gc.collect()
        teacher = new_teacher

    if weight_delta_student:
        untrained_base = AutoModelForCausalLM.from_pretrained(
            untrained_student_base_name_or_path,
            config=student_config_for_load,
            dtype=dtype,
        )
        untrained_finetuned = AutoModelForCausalLM.from_pretrained(
            untrained_student_finetuned_name_or_path,
            config=student_config_for_load,
            dtype=dtype,
        )
        _add_state_dict_delta(
            target=untrained_finetuned,
            plus=student,
            minus=untrained_base,
            alpha=weight_delta_alpha,
        )
        del student, untrained_base
        gc.collect()
        student = untrained_finetuned

    patch_fn = _patch_first_k_layers if patch_first_k_layers else _patch_last_k_layers
    intermediate = patch_fn(
        student, teacher, k=num_layers_to_patch, student_config=student_config
    )
    intermediate.config.patch_first_k_layers = patch_first_k_layers

    del student, teacher
    gc.collect()
    return intermediate, tokenizer
