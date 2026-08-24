from dataclasses import dataclass, field
from typing import Optional, Union

from transformers import TrainingArguments as TA

# Teacher checkpoints grouped by the decoder-layer class FSDP should wrap.
_TEACHER_DECODER_LAYERS = {
    "Qwen3DecoderLayer": [
        "Qwen/Qwen3-4B-Base",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-4B-Thinking-2507",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-14B-Base",
    ],
    "LlamaDecoderLayer": [
        "meta-llama/Llama-3.1-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
    "Olmo3ForCausalLM": [
        "allenai/Olmo-3-1025-7B",
        "allenai/Olmo-3-7B-Instruct",
        "allenai/Olmo-3-7B-Think",
    ],
}

fsdp_config = {
    model: {
        "transformer_layer_cls_to_wrap": [layer_cls],
        "sync_module_states": "false",
    }
    for layer_cls, models in _TEACHER_DECODER_LAYERS.items()
    for model in models
}


@dataclass
class TrainingArguments(TA):
    save_directory: Optional[str] = field(
        default=None,
        metadata={
            "help": "The base directory where the model checkpoints will be saved."
        },
    )
    per_device_train_batch_size: int = field(
        default=2,
        metadata={"help": "Batch size per device accelerator core/CPU for training."},
    )
    per_device_eval_batch_size: int = field(
        default=8,
        metadata={"help": "Batch size per device accelerator core/CPU for evaluation."},
    )
    num_train_epochs: float = field(
        default=1.0, metadata={"help": "Total number of training epochs to perform."}
    )
    gradient_accumulation_steps: int = field(
        default=256,
        metadata={
            "help": "Number of updates steps to accumulate before performing a backward/update pass."
        },
    )
    eval_strategy: str = field(
        default="steps",
        metadata={"help": "The evaluation strategy to use."},
    )
    eval_steps: Optional[float] = field(
        default=10,
        metadata={
            "help": (
                "Run an evaluation every X steps. Should be an integer or a float in range `[0,1)`. "
                "If smaller than 1, will be interpreted as ratio of total training steps."
            )
        },
    )
    save_strategy: str = field(
        default="no", metadata={"help": "When to save checkpoints"}
    )
    save_steps: Optional[int] = field(
        default=10000, metadata={"help": "How often to save a model"}
    )
    save_total_limit: Optional[int] = field(
        default=None,
        metadata={
            "help": "How many checkpoints to save before the oldest is overwritten"
        },
    )
    save_phase_transition_checkpoint: bool = field(
        default=False,
        metadata={"help": "Whether to save a checkpoint at phase transition."},
    )
    logging_dir: Optional[str] = field(
        default=None, metadata={"help": "Tensorboard log dir."}
    )
    logging_strategy: str = field(
        default="steps",
        metadata={"help": "The logging strategy to use."},
    )
    logging_first_step: bool = field(
        default=False, metadata={"help": "Log the first global_step"}
    )
    logging_steps: float = field(
        default=5,
        metadata={
            "help": (
                "Log every X updates steps. Should be an integer or a float in range `[0,1)`. "
                "If smaller than 1, will be interpreted as ratio of total training steps."
            )
        },
    )
    report_to: Union[None, str, list[str]] = field(
        default="none",
        metadata={
            "help": "The list of integrations to report the results and logs to."
        },
    )
    max_steps: int = field(
        default=500,
        metadata={
            "help": "If > 0: set total number of training steps to perform. Override num_train_epochs."
        },
    )
    seed: int = field(
        default=0,
        metadata={"help": "Random seed that will be set at the beginning of training."},
    )
    learning_rate: float = field(
        default=3e-4, metadata={"help": "The initial learning rate for AdamW."}
    )
    adam_beta1: float = field(
        default=0.9, metadata={"help": "Beta1 for AdamW optimizer"}
    )
    adam_beta2: float = field(
        default=0.95, metadata={"help": "Beta2 for AdamW optimizer"}
    )
    adam_epsilon: float = field(
        default=1e-8, metadata={"help": "Epsilon for AdamW optimizer."}
    )
    lr_scheduler_type: str = field(
        default="cosine",
        metadata={"help": "The scheduler type to use."},
    )
    warmup_ratio: float = field(
        default=0.01,
        metadata={"help": "Linear warmup over warmup_ratio fraction of total steps."},
    )
    weight_decay: float = field(
        default=0.1, metadata={"help": "Weight decay for AdamW if we apply some."}
    )
    max_grad_norm: float = field(default=1.0, metadata={"help": "Max gradient norm."})
    fp16: bool = field(
        default=False,
        metadata={"help": "Whether to use fp16 (mixed) precision instead of 32-bit"},
    )
    bf16: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to use bf16 (mixed) precision instead of 32-bit. Requires Ampere or higher NVIDIA"
                " architecture or using CPU (use_cpu) or Ascend NPU. This is an experimental API and it may change."
            )
        },
    )

    ## Custom arguments that we add for Boomerang Distillation
    use_cross_entropy: bool = field(
        default=True,
        metadata={"help": "Whether to use cross-entropy loss."},
    )
    cross_entropy_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for the cross-entropy loss."},
    )
    use_kl_loss: bool = field(
        default=True,
        metadata={"help": "Whether to use KL divergence loss on the logits."},
    )
    kl_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight for the KL divergence loss."},
    )
    T: float = field(
        default=1.0,
        metadata={"help": "Temperature for the KL divergence loss."},
    )
    use_cosine_loss: bool = field(
        default=True,
        metadata={"help": "Whether to use cosine embedding loss on the hidden states."},
    )
    cosine_loss_weight: float = field(
        default=2.0,
        metadata={
            "help": "Weight for the cosine embedding loss. This weight is divided by the number of aligned hidden states during training."
        },
    )
    teacher_fsdp: bool = field(
        default=False,
        metadata={
            "help": "Whether to use FSDP for the teacher model. If True, the teacher model will be wrapped in FSDP."
        },
    )
    run_name: str = field(
        default=None, # default is generated based on the model and training parameters
        metadata={
            "help": "The name of the wandb run. If not provided, the run name will be generated based on the model and training parameters."
        },
    )
    num_devices: int = field(
        default=4,
        metadata={"help": "Number of devices used for training."},
    )
    phase_1_steps: int = field(
        default=225,
        metadata={"help": "Number of steps to use for the first phase of training."},
    )
    phase_2_steps: int = field(
        default=250,
        metadata={"help": "Number of steps to use for the second phase of training."},
    )
    phase_1_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Batch size per device for phase 1. If None, uses per_device_train_batch_size."},
    )
    phase_1_gradient_accumulation_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Gradient accumulation steps for phase 1. If None, uses gradient_accumulation_steps."},
    )
    phase_2_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Batch size per device for phase 2. If None, uses per_device_train_batch_size."},
    )
    phase_2_gradient_accumulation_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Gradient accumulation steps for phase 2. If None, uses gradient_accumulation_steps."},
    )
    phase_1_cross_entropy_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "CE loss weight for phase 1. If None, uses cross_entropy_loss_weight."},
    )
    phase_1_kl_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "KL loss weight for phase 1. If None, uses kl_loss_weight."},
    )
    phase_1_cosine_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Cosine loss weight for phase 1. If None, uses cosine_loss_weight."},
    )
    phase_2_cross_entropy_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "CE loss weight for phase 2. If None, uses cross_entropy_loss_weight."},
    )
    phase_2_kl_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "KL loss weight for phase 2. If None, uses kl_loss_weight."},
    )
    phase_2_cosine_loss_weight: Optional[float] = field(
        default=None,
        metadata={"help": "Cosine loss weight for phase 2. If None, uses cosine_loss_weight."},
    )

    def __post_init__(self):
        # note: set fsdp_config to a teacher model name to replicate the settings we use for that teacher model in the paper
        if isinstance(self.fsdp_config, str) and self.fsdp_config in fsdp_config:
            self.fsdp_config = fsdp_config[self.fsdp_config]
            self.fsdp = "full_shard auto_wrap"
        super().__post_init__()
