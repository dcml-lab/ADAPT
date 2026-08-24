from typing import Optional

from transformers import PreTrainedTokenizer

from train.dataset_pipeline.mixture import prepare_the_pile_and_nemotron
from train.dataset_pipeline.nemotron import prepare_nemotron
from train.dataset_pipeline.the_pile import prepare_the_pile

# Per-mixture defaults, applied only where the caller left a value unset.
MIXTURE_DEFAULTS = {
    "the_pile_and_nemotron_thinking": {
        "nemotron_variant": "thinking",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 512,
        "num_devices": 4,
        "phase_1_steps": 225,
        "phase_2_steps": 250,
    },
    "the_pile_and_nemotron_thinking_off": {
        "nemotron_variant": "thinking_off",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 512,
        "num_devices": 4,
        "phase_1_steps": 225,
        "phase_2_steps": 250,
    },
}

NEMOTRON_VARIANTS = {
    "nemotron_thinking": "thinking",
    "nemotron_thinking_off": "thinking_off",
}

THE_PILE = "EleutherAI/the_pile_deduplicated"


def prepare_dataset(
    dataset_name: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    seed: int,
    per_device_train_batch_size: Optional[int] = None,
    gradient_accumulation_steps: Optional[int] = None,
    num_devices: Optional[int] = None,
    phase_1_steps: Optional[int] = None,
    phase_2_steps: Optional[int] = None,
    phase_1_batch_size: Optional[int] = None,
    phase_1_gradient_accumulation_steps: Optional[int] = None,
    phase_2_batch_size: Optional[int] = None,
    phase_2_gradient_accumulation_steps: Optional[int] = None,
    pile_skip_examples: int = 0,
    nemotron_skip_examples: int = 0,
):
    """
    Build the train and eval datasets named by ``dataset_name``.

    Single-source datasets ignore the batch and phase arguments; the two-phase
    mixtures use them to decide how many examples each phase consumes.
    """
    if dataset_name == THE_PILE:
        return prepare_the_pile(tokenizer, max_length, seed)

    if dataset_name in NEMOTRON_VARIANTS:
        return prepare_nemotron(
            tokenizer, max_length, seed, variant=NEMOTRON_VARIANTS[dataset_name]
        )

    if dataset_name in MIXTURE_DEFAULTS:
        defaults = MIXTURE_DEFAULTS[dataset_name]
        return prepare_the_pile_and_nemotron(
            tokenizer,
            max_length,
            seed,
            nemotron_variant=defaults["nemotron_variant"],
            pile_steps=phase_1_steps or defaults["phase_1_steps"],
            nemotron_steps=phase_2_steps or defaults["phase_2_steps"],
            per_device_train_batch_size=(
                per_device_train_batch_size or defaults["per_device_train_batch_size"]
            ),
            gradient_accumulation_steps=(
                gradient_accumulation_steps or defaults["gradient_accumulation_steps"]
            ),
            num_devices=num_devices or defaults["num_devices"],
            phase_1_batch_size=phase_1_batch_size,
            phase_1_gradient_accumulation_steps=phase_1_gradient_accumulation_steps,
            phase_2_batch_size=phase_2_batch_size,
            phase_2_gradient_accumulation_steps=phase_2_gradient_accumulation_steps,
            pile_skip_examples=pile_skip_examples,
            nemotron_skip_examples=nemotron_skip_examples,
        )

    valid = [THE_PILE, *NEMOTRON_VARIANTS, *MIXTURE_DEFAULTS]
    raise ValueError(
        f"Dataset {dataset_name!r} not found. Expected one of: {', '.join(valid)}"
    )
