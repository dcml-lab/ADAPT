import argparse
import functools
import gc
import json
import os
from typing import Dict, List, Tuple

import torch
from dotenv import load_dotenv
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    HfArgumentParser,
    Trainer,
    TrainerCallback,
    set_seed,
)

try:
    import wandb
except ImportError:
    wandb = None

from patching.patch import _add_state_dict_delta
from patching.utils import cut_layers
from train.data_args import DataArguments
from train.dataset_router import prepare_dataset
from train.model_args import ModelArguments, resolve_layer_init
from train.training_args import TrainingArguments

load_dotenv()


def is_main_process() -> bool:
    try:
        import torch.distributed as dist

        return (
            not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0
        )
    except Exception:
        return True


class PhaseTransitionCallback(TrainerCallback):
    """
    Switch the trainer from phase 1 to phase 2 once ``phase_1_steps`` is reached.

    Two-phase distillation changes the batch size, gradient accumulation, and
    loss weights partway through training. The trainer is passed by a mutable
    holder because it does not exist yet when its callbacks are constructed.
    """

    def __init__(self, trainer_ref_holder: dict = None):
        super().__init__()
        self.trainer_ref_holder = trainer_ref_holder

    def on_step_end(self, args, state, control, **kwargs):
        trainer = (
            self.trainer_ref_holder.get("trainer") if self.trainer_ref_holder else None
        )
        if trainer is None or not hasattr(trainer, "_phase_transitioned"):
            return
        if trainer._phase_transitioned or state.global_step < args.phase_1_steps:
            return

        current_step = state.global_step
        if is_main_process():
            print(f"\n{'=' * 60}")
            print(f"Transitioning to Phase 2 at step {current_step}")
            print(
                f"Batch size: {args.per_device_train_batch_size} "
                f"-> {trainer.phase_2_batch_size}"
            )
            print(
                f"Gradient accumulation: {args.gradient_accumulation_steps} "
                f"-> {trainer.phase_2_gradient_accumulation_steps}"
            )
            print(
                f"Loss weights: "
                f"CE={trainer.cross_entropy_loss_weight}->{trainer.phase_2_cross_entropy_loss_weight}, "
                f"KL={trainer.kl_loss_weight}->{trainer.phase_2_kl_loss_weight}, "
                f"Cosine={trainer.cosine_loss_weight}->{trainer.phase_2_cosine_loss_weight}"
            )
            print(f"{'=' * 60}\n")

        for target in (args, trainer.args):
            target.per_device_train_batch_size = trainer.phase_2_batch_size
            target.gradient_accumulation_steps = (
                trainer.phase_2_gradient_accumulation_steps
            )

        trainer.cross_entropy_loss_weight = trainer.phase_2_cross_entropy_loss_weight
        trainer.kl_loss_weight = trainer.phase_2_kl_loss_weight
        trainer.cosine_loss_weight = trainer.phase_2_cosine_loss_weight

        # Drop the cached dataloader so it is rebuilt with the new batch size.
        if hasattr(trainer, "_train_dataloader"):
            delattr(trainer, "_train_dataloader")

        trainer._phase_transitioned = True

        if trainer.args.save_phase_transition_checkpoint:
            checkpoint_dir = os.path.join(
                trainer.args.output_dir, f"checkpoint-{current_step}"
            )
            trainer._save(checkpoint_dir)
            if is_main_process():
                print(f"Checkpoint saved at phase transition: {checkpoint_dir}")


def get_layer_mappings(
    first_layers_to_keep: int = 1,
    last_layers_to_keep: int = 2,
    alternate_every_n_layers: int = 2,
    num_layers: int = 36,
) -> Tuple[Dict[int, int], List[int]]:
    """
    Map student layers onto teacher blocks and list the teacher layers to prune.

    Hidden-state index 0 is the embedding output, so transformer block outputs
    start at index 1.

    Args:
        first_layers_to_keep: Number of initial teacher layers to keep.
        last_layers_to_keep: Number of final teacher layers to keep.
        alternate_every_n_layers: Keep every n-th layer in between.
        num_layers: Total number of teacher layers.

    Returns:
        ``(aligned_layers, layers_to_cut)`` — a student-to-teacher hidden-state
        index mapping, and the teacher layers to prune.
    """
    aligned_layers = {i: i for i in range(first_layers_to_keep)}

    # Walk the interior of the teacher, keeping every alternate_every_n_layers-th layer.
    align_idxs = []
    teacher_idx = first_layers_to_keep + alternate_every_n_layers - 1
    while teacher_idx <= num_layers - last_layers_to_keep:
        align_idxs.append(teacher_idx)
        teacher_idx += alternate_every_n_layers

    largest_aligned = 0
    for i, idx in enumerate(align_idxs):
        aligned_layers[i + first_layers_to_keep] = idx
        largest_aligned = i + first_layers_to_keep

    for i in range(num_layers - last_layers_to_keep + 1, num_layers):
        largest_aligned += 1
        aligned_layers[largest_aligned] = i
    aligned_layers[-1] = -1

    layers_to_cut = []
    for idx in align_idxs:
        for i in range(alternate_every_n_layers - 1, 0, -1):
            layers_to_cut.append(idx - i)

    return aligned_layers, layers_to_cut


def prepare_student(
    teacher_model: AutoModelForCausalLM,
    layers_to_cut: List[int],
    random_initialization: bool = False,
) -> AutoModelForCausalLM:
    """
    Build the student by pruning the teacher, or by pruning a randomly
    initialized model of the same architecture.

    Args:
        teacher_model: The teacher model to prune.
        layers_to_cut: Teacher layer indices to remove.
        random_initialization: If True, start from random weights instead of the
            teacher's, keeping the same architecture.
    """
    if random_initialization:
        config = teacher_model.config
        config.dtype = torch.bfloat16
        config.attn_implementation = "flash_attention_2"
        config.use_cache = False
        source_model = AutoModelForCausalLM.from_config(config)
    else:
        source_model = teacher_model

    student_model = cut_layers(source_model, layers_to_cut)
    student_model.requires_grad_(True)
    return student_model


def compute_distillation_losses(
    student_logits,
    teacher_logits,
    student_hidden_states,
    teacher_hidden_states,
    labels,
    aligned_layers,
    vocab_size,
    kl_loss_weight=0.1,
    cosine_loss_weight=2.0,
    cross_entropy_loss_weight=1.0,
    T=1.0,
    compute_ce=True,
    compute_kl=True,
    compute_cosine=True,
):
    """
    Compute the distillation losses. Usable outside the Trainer.

    Args:
        student_logits: ``(B, seq_len, V)`` student logits.
        teacher_logits: ``(B, seq_len, V)`` teacher logits, or None.
        student_hidden_states: Tuple of student hidden states, or None.
        teacher_hidden_states: Tuple of teacher hidden states, or None.
        labels: ``(B, seq_len)`` labels, with -100 at ignored positions.
        aligned_layers: Maps student hidden-state indices to teacher indices.
        vocab_size: Vocabulary size, for the CE loss.
        kl_loss_weight: Weight on the KL term in the total.
        cosine_loss_weight: Weight on the cosine term in the total.
        cross_entropy_loss_weight: Weight on the CE term in the total.
        T: Temperature for the KL softmax.
        compute_ce: Whether to compute cross-entropy loss.
        compute_kl: Whether to compute KL divergence loss.
        compute_cosine: Whether to compute cosine embedding loss.

    Returns:
        Dict of ``ce_loss``, ``kl_loss``, ``cosine_loss``, ``total_loss``.
    """
    device = student_logits.device
    mask = (labels != -100)[..., 1:]

    if compute_ce:
        pred_logits = student_logits[..., :-1, :].contiguous()
        shifted_labels = labels[..., 1:].contiguous()
        ce_loss = nn.CrossEntropyLoss()(
            pred_logits.view(-1, vocab_size), shifted_labels.view(-1)
        )
    else:
        ce_loss = torch.tensor(0.0, device=device, dtype=torch.bfloat16)

    kl_loss = torch.tensor(0.0, device=device, dtype=torch.bfloat16)
    if compute_kl:
        if teacher_logits is None:
            raise ValueError("Teacher logits are required for KL loss")
        resp_mask = mask.reshape(-1)
        vocab = student_logits.size(-1)
        teacher_logits_resp = teacher_logits[..., :-1, :].reshape(-1, vocab)[resp_mask]
        student_logits_resp = student_logits[..., :-1, :].reshape(-1, vocab)[resp_mask]

        soft_targets = nn.functional.softmax(teacher_logits_resp / T, dim=-1)
        soft_prob = nn.functional.log_softmax(student_logits_resp / T, dim=-1)
        kl_loss = nn.KLDivLoss(reduction="batchmean")(soft_prob, soft_targets) * (T**2)

        del teacher_logits_resp, student_logits_resp, soft_targets, soft_prob

    cosine_loss = torch.tensor(0.0, device=device, dtype=torch.bfloat16)
    if compute_cosine:
        if (
            student_hidden_states is None
            or teacher_hidden_states is None
            or aligned_layers is None
        ):
            raise ValueError(
                "Student hidden states, teacher hidden states, and aligned layers "
                "are required for cosine loss"
            )
        num_aligned_layers = len(aligned_layers)
        hid_dim = student_hidden_states[-1].size(-1)
        expanded_mask = mask.unsqueeze(-1).expand(-1, -1, hid_dim)
        rep_loss_fn = nn.CosineEmbeddingLoss()

        for s_idx, t_idx in aligned_layers.items():
            curr_s_hidden = torch.masked_select(
                student_hidden_states[s_idx][:, :-1, :], expanded_mask
            ).view(-1, hid_dim)
            curr_t_hidden = torch.masked_select(
                teacher_hidden_states[t_idx][:, :-1, :], expanded_mask
            ).view(-1, hid_dim)
            target = curr_s_hidden.new(curr_s_hidden.size(0)).fill_(1)

            cosine_loss += (
                rep_loss_fn(
                    curr_t_hidden.float(), curr_s_hidden.float(), target.float()
                )
                / num_aligned_layers
            )

            del curr_s_hidden, curr_t_hidden, target

    total_loss = cross_entropy_loss_weight * ce_loss
    if compute_kl:
        total_loss = total_loss + kl_loss_weight * kl_loss
    if compute_cosine:
        total_loss = total_loss + cosine_loss_weight * cosine_loss

    return {
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "cosine_loss": cosine_loss,
        "total_loss": total_loss,
    }


class BoomerangDistillationTrainer(Trainer):
    """
    Trainer adding distillation losses against a teacher model: KL divergence on
    the logits, and cosine embedding loss between each student layer's output
    hidden states and those of its corresponding teacher block.

    Supports two-phase training, where batch size, gradient accumulation, and
    loss weights change at ``phase_1_steps`` (see ``PhaseTransitionCallback``).

    Args:
        args: Training arguments.
        teacher_model: The teacher model used for distillation.
        aligned_layers: Student-to-teacher hidden-state index mapping.
        **kwargs: Passed through to ``Trainer``.
    """

    def __init__(
        self,
        args,
        teacher_model: AutoModelForCausalLM = None,
        aligned_layers: dict = None,
        **kwargs,
    ):
        super().__init__(args=args, **kwargs)

        teacher_model.eval()
        teacher_model.requires_grad_(False)

        if self.args.teacher_fsdp:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp import ShardingStrategy
            from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

            layer_cls_name = self.args.fsdp_config["transformer_layer_cls_to_wrap"][0]
            auto_wrap_policy = functools.partial(
                lambda_auto_wrap_policy,
                lambda_fn=lambda m, *_, **__: type(m).__name__ == layer_cls_name,
            )
            self.teacher_model = FSDP(
                teacher_model,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=ShardingStrategy.FULL_SHARD,
            )
        else:
            self.teacher_model = teacher_model.to(self.args.device)

        local_params = sum(p.numel() for p in self.teacher_model.parameters())
        print(
            f"Teacher Shard Size: {local_params / 1e9:.2f}B parameters "
            f"({(local_params * 2) / 1e6:.2f} MB)"
        )

        def phase_weight(phase_value, default):
            return default if phase_value is None else phase_value

        self.phase_1_cross_entropy_loss_weight = phase_weight(
            args.phase_1_cross_entropy_loss_weight, args.cross_entropy_loss_weight
        )
        self.phase_1_kl_loss_weight = phase_weight(
            args.phase_1_kl_loss_weight, args.kl_loss_weight
        )
        self.phase_1_cosine_loss_weight = phase_weight(
            args.phase_1_cosine_loss_weight, args.cosine_loss_weight
        )
        self.phase_2_cross_entropy_loss_weight = phase_weight(
            args.phase_2_cross_entropy_loss_weight, args.cross_entropy_loss_weight
        )
        self.phase_2_kl_loss_weight = phase_weight(
            args.phase_2_kl_loss_weight, args.kl_loss_weight
        )
        self.phase_2_cosine_loss_weight = phase_weight(
            args.phase_2_cosine_loss_weight, args.cosine_loss_weight
        )

        self.cross_entropy_loss_weight = self.phase_1_cross_entropy_loss_weight
        self.kl_loss_weight = self.phase_1_kl_loss_weight
        self.cosine_loss_weight = self.phase_1_cosine_loss_weight

        self.aligned_layers = aligned_layers if aligned_layers is not None else {-1: -1}

        self.use_cross_entropy = args.use_cross_entropy
        self.use_kl_loss = args.use_kl_loss
        self.use_cosine_loss = args.use_cosine_loss
        assert (
            self.use_cross_entropy or self.use_kl_loss or self.use_cosine_loss
        ), "At least one loss term must be used"
        if self.use_kl_loss or self.use_cosine_loss:
            assert self.teacher_model is not None, (
                "Teacher model must be provided if using KL or cosine loss"
            )

        self.T = args.T

        self.phase_1_batch_size = (
            args.phase_1_batch_size or args.per_device_train_batch_size
        )
        self.phase_1_gradient_accumulation_steps = (
            args.phase_1_gradient_accumulation_steps or args.gradient_accumulation_steps
        )
        self.phase_2_batch_size = (
            args.phase_2_batch_size or args.per_device_train_batch_size
        )
        self.phase_2_gradient_accumulation_steps = (
            args.phase_2_gradient_accumulation_steps or args.gradient_accumulation_steps
        )

        self.args.per_device_train_batch_size = self.phase_1_batch_size
        self.args.gradient_accumulation_steps = (
            self.phase_1_gradient_accumulation_steps
        )
        self._phase_transitioned = False
        self._micro_step = 0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs, output_hidden_states=True)

            vocab_size = (
                model.module.config.vocab_size
                if hasattr(model, "module")
                else model.config.vocab_size
            )

            # KL and cosine are training-only; CE is always computed at eval.
            compute_kl = model.training and self.use_kl_loss
            compute_cosine = model.training and self.use_cosine_loss
            compute_ce = self.use_cross_entropy or not model.training

            teacher_logits = None
            teacher_hidden_states = None
            if compute_kl or compute_cosine:
                with torch.no_grad():
                    teacher_outputs = self.teacher_model(
                        **inputs, output_hidden_states=True
                    )
                teacher_logits = teacher_outputs.logits
                teacher_hidden_states = teacher_outputs.hidden_states

            losses = compute_distillation_losses(
                student_logits=outputs.logits,
                teacher_logits=teacher_logits,
                student_hidden_states=outputs.hidden_states,
                teacher_hidden_states=teacher_hidden_states,
                labels=inputs.get("labels"),
                aligned_layers=self.aligned_layers,
                vocab_size=vocab_size,
                kl_loss_weight=self.kl_loss_weight,
                cosine_loss_weight=self.cosine_loss_weight,
                cross_entropy_loss_weight=self.cross_entropy_loss_weight,
                T=self.T,
                compute_ce=compute_ce,
                compute_kl=compute_kl,
                compute_cosine=compute_cosine,
            )

            if compute_kl or compute_cosine:
                del teacher_outputs

        total_loss = losses["total_loss"]

        if model.training:
            self._micro_step += 1
            if (
                is_main_process()
                and wandb is not None
                and getattr(wandb, "run", None) is not None
                and self._micro_step % self.args.gradient_accumulation_steps == 0
            ):
                ce = losses["ce_loss"].detach().item()
                kl = losses["kl_loss"].detach().item()
                cosine = losses["cosine_loss"].detach().item()
                wandb.log(
                    {
                        "CrossEntropy Loss": ce,
                        "KL Loss": kl,
                        "Cosine Loss": cosine,
                        "CrossEntropy Loss weighted": ce
                        * self.cross_entropy_loss_weight,
                        "KL Loss weighted": kl * self.kl_loss_weight,
                        "Cosine Loss weighted": cosine * self.cosine_loss_weight,
                        "Total Loss": total_loss.detach().item(),
                    }
                )

        return (total_loss, outputs) if return_outputs else total_loss


def create_model_out_str(args: argparse.Namespace) -> str:
    """Build the checkpoint directory name encoding the run's configuration."""
    model_out_str = args.teacher_model_name_or_path.split("/")[-1]
    if getattr(args, "distillation_teacher_model_name_or_path", None):
        distill_slug = args.distillation_teacher_model_name_or_path.split("/")[-1]
        model_out_str += f"_distill_{distill_slug}"
    model_out_str += f"_initialization_every_{args.alternate_every_n_layers}"
    model_out_str += (
        f"_first_{args.first_layers_to_keep}_last_{args.last_layers_to_keep}"
    )
    model_out_str += f"_random_{args.random_initialization}"
    model_out_str += f"_cross_entropy_{args.use_cross_entropy}"
    model_out_str += f"_distill_loss_{args.use_kl_loss}_{args.kl_loss_weight}_{args.T}"
    model_out_str += f"_cosine_loss_{args.use_cosine_loss}_{args.cosine_loss_weight}"
    model_out_str += f"_{args.seed}_{args.max_steps}"
    return model_out_str


def _load_causal_lm(name_or_path: str) -> AutoModelForCausalLM:
    return AutoModelForCausalLM.from_pretrained(
        name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )


def build_weight_delta_student(args) -> AutoModelForCausalLM:
    """
    Initialize the student by transferring a distillation delta across teachers.

    Computes ``untrained_finetuned + alpha * (student - untrained_base)``, so a
    student distilled against the base teacher can be carried onto a student
    pruned from the finetuned teacher without redistilling.
    """
    assert args.student_model_name_or_path is not None, (
        "--student_model_name_or_path is required when --weight_delta_student is "
        "set (it acts as the trained student paired with the base teacher)."
    )
    assert (
        args.untrained_student_base_name_or_path is not None
        and args.untrained_student_finetuned_name_or_path is not None
    ), (
        "--untrained_student_base_name_or_path and "
        "--untrained_student_finetuned_name_or_path are required when "
        "--weight_delta_student is set."
    )

    trained_student_base = _load_causal_lm(args.student_model_name_or_path)
    untrained_base = _load_causal_lm(args.untrained_student_base_name_or_path)
    untrained_finetuned = _load_causal_lm(
        args.untrained_student_finetuned_name_or_path
    )

    _add_state_dict_delta(
        target=untrained_finetuned,
        plus=trained_student_base,
        minus=untrained_base,
        alpha=args.weight_delta_alpha,
    )

    del trained_student_base, untrained_base
    gc.collect()
    torch.cuda.empty_cache()

    untrained_finetuned.requires_grad_(True)
    return untrained_finetuned


def main():
    hfparser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = hfparser.parse_args_into_dataclasses()
    args = argparse.Namespace(
        **vars(model_args), **vars(data_args), **vars(training_args)
    )

    if args.seed is not None:
        set_seed(args.seed)

    # Resolve before naming the output directory, so the run's directory records
    # the layer counts actually used.
    args.first_layers_to_keep, args.last_layers_to_keep = resolve_layer_init(
        args.teacher_model_name_or_path,
        args.first_layers_to_keep,
        args.last_layers_to_keep,
    )

    args.output_dir = f"{args.save_directory}/models/{create_model_out_str(args)}"
    training_args.output_dir = args.output_dir

    tokenizer_source = (
        args.tokenizer_model
        or args.distillation_teacher_model_name_or_path
        or args.teacher_model_name_or_path
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    init_teacher = _load_causal_lm(args.teacher_model_name_or_path)
    init_teacher.eval()
    init_teacher.requires_grad_(False)

    aligned_layers, layers_to_cut = get_layer_mappings(
        args.first_layers_to_keep,
        args.last_layers_to_keep,
        args.alternate_every_n_layers,
        init_teacher.config.num_hidden_layers,
    )

    if is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
        student_config_dct = {
            "init_teacher_model_name_or_path": args.teacher_model_name_or_path,
            "pruned_teacher_layers": layers_to_cut,
            "copied_teacher_layers": [
                layer
                for layer in range(init_teacher.config.num_hidden_layers)
                if layer not in layers_to_cut
            ],
        }
        if args.distillation_teacher_model_name_or_path is not None:
            student_config_dct["distillation_teacher_model_name_or_path"] = (
                args.distillation_teacher_model_name_or_path
            )
        with open(f"{args.output_dir}/student_config.json", "w") as f:
            json.dump(student_config_dct, f)

    if args.weight_delta_student:
        student_model = build_weight_delta_student(args)
    elif args.student_model_name_or_path is None:
        # Default: initialize the student by pruning the init teacher.
        student_model = prepare_student(
            init_teacher, layers_to_cut, args.random_initialization
        )
    else:
        student_model = _load_causal_lm(args.student_model_name_or_path)
        student_model.requires_grad_(True)

    if args.distillation_teacher_model_name_or_path is None:
        distill_teacher = init_teacher
    else:
        del init_teacher
        gc.collect()
        torch.cuda.empty_cache()
        distill_teacher = _load_causal_lm(
            args.distillation_teacher_model_name_or_path
        )
        distill_teacher.eval()
        distill_teacher.requires_grad_(False)

    gc.collect()
    torch.cuda.empty_cache()
    student_model.train()

    tokenized_train, eval_dataset = prepare_dataset(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        max_length=args.max_length,
        seed=args.seed,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_devices=args.num_devices,
        phase_1_steps=args.phase_1_steps,
        phase_2_steps=args.phase_2_steps,
        phase_1_batch_size=args.phase_1_batch_size,
        phase_1_gradient_accumulation_steps=args.phase_1_gradient_accumulation_steps,
        phase_2_batch_size=args.phase_2_batch_size,
        phase_2_gradient_accumulation_steps=args.phase_2_gradient_accumulation_steps,
    )

    # The callback needs the trainer, which does not exist until after the
    # trainer is constructed with its callbacks.
    trainer_ref = {}
    trainer = BoomerangDistillationTrainer(
        model=student_model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        processing_class=tokenizer,
        data_collator=data_collator,
        teacher_model=distill_teacher,
        aligned_layers=aligned_layers,
        callbacks=[PhaseTransitionCallback(trainer_ref)],
    )
    trainer_ref["trainer"] = trainer

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
