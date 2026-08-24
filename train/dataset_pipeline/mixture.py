from typing import Any, Dict, Iterator

from datasets import IterableDataset, concatenate_datasets
from transformers import PreTrainedTokenizer

from train.dataset_pipeline.nemotron import prepare_nemotron
from train.dataset_pipeline.the_pile import prepare_the_pile

EVAL_EXAMPLES_PER_SOURCE = 256


def prepare_the_pile_and_nemotron(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    seed: int,
    nemotron_variant: str = "thinking",
    pile_steps: int = 225,
    nemotron_steps: int = 250,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 512,
    num_devices: int = 4,
    pile_padding_strategy: str = "concatenate",
    nemotron_padding_strategy: str = "max_length",
    phase_1_batch_size: int = None,
    phase_1_gradient_accumulation_steps: int = None,
    phase_2_batch_size: int = None,
    phase_2_gradient_accumulation_steps: int = None,
    pile_skip_examples: int = 0,
    nemotron_skip_examples: int = 0,
):
    """
    Two-phase dataset: The Pile for ``pile_steps``, then Nemotron for
    ``nemotron_steps``.

    The switch happens by example count, so the per-phase batch size and
    gradient accumulation must match what the trainer uses in each phase or the
    two will drift out of step.

    Args:
        tokenizer: Tokenizer instance.
        max_length: Maximum sequence length.
        seed: Shuffle seed.
        nemotron_variant: ``"thinking"`` or ``"thinking_off"``.
        pile_steps: Training steps to draw from The Pile (phase 1).
        nemotron_steps: Training steps to draw from Nemotron (phase 2).
        per_device_train_batch_size: Fallback batch size for either phase.
        gradient_accumulation_steps: Fallback gradient accumulation for either phase.
        num_devices: Number of training devices.
        pile_padding_strategy: Padding strategy for The Pile.
        nemotron_padding_strategy: Padding strategy for Nemotron.
        phase_1_batch_size: Phase 1 batch size per device.
        phase_1_gradient_accumulation_steps: Phase 1 gradient accumulation.
        phase_2_batch_size: Phase 2 batch size per device.
        phase_2_gradient_accumulation_steps: Phase 2 gradient accumulation.
        pile_skip_examples: Pile examples to skip, for resuming mid-run.
        nemotron_skip_examples: Nemotron examples to skip, for resuming mid-run.

    Returns:
        ``(tokenized_train, eval_dataset)``, where the eval set draws equally
        from both sources.
    """
    phase_1_examples_per_step = (
        (phase_1_batch_size or per_device_train_batch_size)
        * (phase_1_gradient_accumulation_steps or gradient_accumulation_steps)
        * num_devices
    )
    phase_2_examples_per_step = (
        (phase_2_batch_size or per_device_train_batch_size)
        * (phase_2_gradient_accumulation_steps or gradient_accumulation_steps)
        * num_devices
    )
    pile_examples_needed = pile_steps * phase_1_examples_per_step
    nemotron_examples_needed = nemotron_steps * phase_2_examples_per_step

    pile_train, pile_eval = prepare_the_pile(
        tokenizer, max_length, seed, pile_padding_strategy
    )
    nemotron_train, nemotron_eval = prepare_nemotron(
        tokenizer,
        max_length,
        seed,
        nemotron_padding_strategy,
        variant=nemotron_variant,
    )

    def combined_generator() -> Iterator[Dict[str, Any]]:
        """Yield from The Pile, then switch to Nemotron."""

        def drain(iterator, count):
            for _ in range(count):
                try:
                    next(iterator)
                except StopIteration:
                    return

        def emit(iterator, count):
            for _ in range(count):
                try:
                    yield next(iterator)
                except StopIteration:
                    return

        pile_iterator = iter(pile_train)
        nemotron_iterator = iter(nemotron_train)

        drain(pile_iterator, pile_skip_examples)
        drain(nemotron_iterator, nemotron_skip_examples)

        yield from emit(pile_iterator, pile_examples_needed)
        yield from emit(nemotron_iterator, nemotron_examples_needed)

    tokenized_train = IterableDataset.from_generator(combined_generator)

    # Give the Pile eval set a labels column so both halves share a schema.
    pile_eval_half = pile_eval.take(EVAL_EXAMPLES_PER_SOURCE).map(
        lambda ex: {**ex, "labels": ex["input_ids"]}
    )
    nemotron_eval_half = nemotron_eval.take(EVAL_EXAMPLES_PER_SOURCE)
    eval_dataset = concatenate_datasets([pile_eval_half, nemotron_eval_half])

    return tokenized_train, eval_dataset
