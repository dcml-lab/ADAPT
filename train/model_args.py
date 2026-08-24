from dataclasses import dataclass, field
from typing import Optional, Tuple

# Per-family defaults for how many teacher layers to keep at each end when
# pruning the student. Llama keeps more at the front; the others keep more at
# the back. Matched against a lowercased teacher name or path.
LAYER_INIT_DEFAULTS = {
    "llama": (2, 1),
    "qwen": (1, 2),
    "olmo": (1, 2),
}
FALLBACK_LAYER_INIT = (1, 2)


def resolve_layer_init(
    teacher_name_or_path: str,
    first_layers_to_keep: Optional[int] = None,
    last_layers_to_keep: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Fill in whichever of the two layer counts was left unset.

    Explicitly passed values always win; only ``None`` is replaced by the
    teacher family's default.
    """
    if first_layers_to_keep is not None and last_layers_to_keep is not None:
        return first_layers_to_keep, last_layers_to_keep

    name = teacher_name_or_path.lower()
    default_first, default_last = FALLBACK_LAYER_INIT
    for family, (family_first, family_last) in LAYER_INIT_DEFAULTS.items():
        if family in name:
            default_first, default_last = family_first, family_last
            break

    resolved_first = (
        default_first if first_layers_to_keep is None else first_layers_to_keep
    )
    resolved_last = default_last if last_layers_to_keep is None else last_layers_to_keep
    print(
        f"Layer initialization: keeping first {resolved_first} and last "
        f"{resolved_last} teacher layers"
    )
    return resolved_first, resolved_last


@dataclass
class ModelArguments:
    teacher_model_name_or_path: Optional[str] = field(
        default="Qwen/Qwen3-4B-Base",
        metadata={
            "help": "Path or Hugging Face id of the teacher used to define layer mappings and to initialize the student (unless student_model_name_or_path is set)."
        },
    )
    tokenizer_model: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path or Hugging Face id to load the tokenizer from. If omitted, uses teacher_model_name_or_path."
        },
    )
    distillation_teacher_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "If set, this teacher is used only for distillation (KL logits and cosine hidden states). If omitted, the same checkpoint as teacher_model_name_or_path is used (single load). For cosine alignment, use a teacher with the same num_hidden_layers and hidden_size as the init teacher; for KL, the same vocab_size."
        },
    )
    student_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path or huggingface identifier of student model"},
    )
    alternate_every_n_layers: int = field(
        default=2,
        metadata={
            "help": "Keep every n-th layer from the teacher model when initializing the student. For example, if set to 2, every second layer will be kept."
        },
    )
    first_layers_to_keep: Optional[int] = field(
        default=None,
        metadata={
            "help": "Number of initial layers to keep from the teacher model when initializing the student. This is in addition to the layers kept by alternate_every_n_layers. Defaults per teacher family: 2 for llama, 1 for qwen and olmo."
        },
    )
    last_layers_to_keep: Optional[int] = field(
        default=None,
        metadata={
            "help": "Number of final layers to keep from the teacher model when initializing the student. This is in addition to the layers kept by alternate_every_n_layers. Defaults per teacher family: 1 for llama, 2 for qwen and olmo."
        },
    )
    random_initialization: bool = field(
        default=False,
        metadata={
            "help": "If True, initialize the student model with random weights instead of copying from the teacher."
        },
    )
    weight_delta_student: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, initialize the student by applying the distillation delta "
                "(student_model_name_or_path - untrained_student_base) across the full "
                "state_dict of untrained_student_finetuned. Requires --student_model_name_or_path, "
                "--untrained_student_base_name_or_path, and --untrained_student_finetuned_name_or_path."
            )
        },
    )
    untrained_student_base_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the untrained student paired with the base teacher (required when --weight_delta_student is set)."
        },
    )
    untrained_student_finetuned_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the untrained student paired with the finetuned teacher (required when --weight_delta_student is set)."
        },
    )
    weight_delta_alpha: float = field(
        default=1.0,
        metadata={
            "help": "Interpolation coefficient for the student weight delta. The update is: untrained_finetuned + alpha * (student - untrained_base). Default 1.0 (full delta transfer)."
        },
    )
