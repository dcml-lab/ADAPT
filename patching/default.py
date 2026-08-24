from copy import deepcopy

import torch
from transformers import AutoModelForCausalLM

from patching.utils import (
    get_layer_cutoffs,
    postprocess_intermediate_model,
    reload_student_model,
)


def _untie_lm_head(model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    """
    Clone a tied lm_head so the teacher matches the structure of patched models.

    When every patchable layer is patched the teacher is returned as-is, and it
    must be untied first to stay structurally comparable to the intermediate
    models it is being compared against.
    """
    if hasattr(model, "lm_head") and hasattr(model.model, "embed_tokens"):
        if model.lm_head.weight is model.model.embed_tokens.weight:
            model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    return model


def _copy_rotary_embeddings(
    intermediate_model: AutoModelForCausalLM,
    teacher_model: AutoModelForCausalLM,
) -> None:
    """Copy the teacher's rotary embeddings, whose attribute name varies by family."""
    for attr in ("rotary_emb", "rotary_embs"):
        if hasattr(teacher_model.model, attr):
            setattr(
                intermediate_model.model,
                attr,
                deepcopy(getattr(teacher_model.model, attr)),
            )
            return


def patch_first_k_layers(
    student_model: AutoModelForCausalLM,
    teacher_model: AutoModelForCausalLM,
    k: int,
    student_config: dict = None,
) -> AutoModelForCausalLM:
    """
    Patch the first k student layers with their corresponding teacher blocks.

    Args:
        student_model: The student model to be patched.
        teacher_model: The teacher model from which layers will be taken.
        k: The number of student layers to patch.
        student_config: Must contain ``copied_teacher_layers`` and ``pruned_teacher_layers``.

    Returns:
        The patched intermediate model.
    """
    assert student_config is not None, "student_config must be provided to patch layers"

    student_idx, teacher_idx = get_layer_cutoffs(
        student_config["copied_teacher_layers"], k, patch_from_last=False
    )
    if student_idx == student_model.config.num_hidden_layers:
        return _untie_lm_head(teacher_model)

    intermediate_model = reload_student_model(
        student_model, teacher_model, student_config["pruned_teacher_layers"]
    )

    teacher_layers = torch.nn.ModuleList(
        [deepcopy(teacher_model.model.layers[i]) for i in range(teacher_idx)]
    )
    student_layers = intermediate_model.model.layers[student_idx:]

    intermediate_model.model.layers = teacher_layers + student_layers
    intermediate_model.model.embed_tokens = deepcopy(teacher_model.model.embed_tokens)

    if getattr(teacher_model.config, "layer_types", None) is not None:
        teacher_layer_types = teacher_model.config.layer_types
        kept = student_config["copied_teacher_layers"]
        intermediate_model.config.layer_types = list(
            teacher_layer_types[:teacher_idx]
        ) + [teacher_layer_types[kept[i]] for i in range(student_idx, len(kept))]

    return postprocess_intermediate_model(intermediate_model)


def patch_last_k_layers(
    student_model: AutoModelForCausalLM,
    teacher_model: AutoModelForCausalLM,
    k: int,
    student_config: dict = None,
) -> AutoModelForCausalLM:
    """
    Patch the last k student layers with their corresponding teacher blocks.

    Args:
        student_model: The student model to be patched.
        teacher_model: The teacher model from which layers will be taken.
        k: The number of student layers to patch.
        student_config: Must contain ``copied_teacher_layers`` and ``pruned_teacher_layers``.

    Returns:
        The patched intermediate model.
    """
    assert student_config is not None, "student_config must be provided to patch layers"

    student_idx, teacher_idx = get_layer_cutoffs(
        student_config["copied_teacher_layers"], k, patch_from_last=True
    )
    if student_idx == 0:
        return _untie_lm_head(teacher_model)

    intermediate_model = reload_student_model(
        student_model, teacher_model, student_config["pruned_teacher_layers"]
    )

    student_layers = intermediate_model.model.layers[:student_idx]
    teacher_layers = torch.nn.ModuleList(
        [
            deepcopy(teacher_model.model.layers[i])
            for i in range(teacher_idx, teacher_model.config.num_hidden_layers)
        ]
    )

    intermediate_model.model.layers = student_layers + teacher_layers
    intermediate_model.model.norm = deepcopy(teacher_model.model.norm)
    _copy_rotary_embeddings(intermediate_model, teacher_model)
    intermediate_model.lm_head = deepcopy(teacher_model.lm_head)

    if getattr(teacher_model.config, "layer_types", None) is not None:
        teacher_layer_types = teacher_model.config.layer_types
        kept = student_config["copied_teacher_layers"]
        intermediate_model.config.layer_types = [
            teacher_layer_types[kept[i]] for i in range(student_idx)
        ] + list(teacher_layer_types[teacher_idx:])

    return postprocess_intermediate_model(intermediate_model)
