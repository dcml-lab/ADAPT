from typing import Any, Dict, Iterator

from datasets import IterableDataset, load_dataset
from transformers import PreTrainedTokenizer

# Skipped for reproducibility with the paper runs; does not affect functionality.
SKIP_EXAMPLES = 50_000
EVAL_EXAMPLES = 512
SHUFFLE_BUFFER_SIZE = 100_000


def prepare_the_pile(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    seed: int,
    padding_strategy: str = "concatenate",
):
    """
    Stream the deduplicated Pile for distillation on unlabeled text.

    Args:
        tokenizer: Tokenizer instance.
        max_length: Maximum sequence length.
        seed: Shuffle seed.
        padding_strategy: ``"concatenate"`` packs documents end to end,
            separated by EOS, into dense ``max_length`` chunks with no padding.
            Any other value is passed to the tokenizer as its padding strategy.

    Returns:
        ``(tokenized_train, eval_dataset)``.
    """
    train_dataset = load_dataset(
        "EleutherAI/the_pile_deduplicated",
        split="train",
        streaming=True,
    )

    test = train_dataset.take(EVAL_EXAMPLES)
    train_dataset = train_dataset.skip(SKIP_EXAMPLES)

    def tokenize_for_eval(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length" if padding_strategy == "concatenate" else padding_strategy,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    eval_dataset = test.map(tokenize_for_eval, batched=True)

    if padding_strategy != "concatenate":
        tokenized_train = train_dataset.shuffle(
            buffer_size=SHUFFLE_BUFFER_SIZE, seed=seed
        ).map(tokenize_for_eval, batched=True)
        return tokenized_train, eval_dataset

    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError(
            "Tokenizer must have an EOS token for the concatenate strategy"
        )

    def tokenize_and_chunk_generator(dataset) -> Iterator[Dict[str, Any]]:
        """Tokenize, join documents with EOS, and yield exact max_length chunks."""
        accumulated_tokens = []
        accumulated_special_mask = []

        for example in dataset:
            tokenized = tokenizer(
                example["text"],
                truncation=True,
                padding=False,
                max_length=max_length,
                return_special_tokens_mask=True,
            )
            input_ids = tokenized["input_ids"]
            special_tokens_mask = tokenized.get(
                "special_tokens_mask", [0] * len(input_ids)
            )

            # Separate documents with EOS (not before the first one).
            if accumulated_tokens:
                accumulated_tokens.append(eos_token_id)
                accumulated_special_mask.append(1)

            accumulated_tokens.extend(input_ids)
            accumulated_special_mask.extend(special_tokens_mask)

            while len(accumulated_tokens) >= max_length:
                yield {
                    "input_ids": accumulated_tokens[:max_length],
                    "attention_mask": [1] * max_length,
                    "special_tokens_mask": accumulated_special_mask[:max_length],
                }
                accumulated_tokens = accumulated_tokens[max_length:]
                accumulated_special_mask = accumulated_special_mask[max_length:]

    tokenized_train = IterableDataset.from_generator(
        tokenize_and_chunk_generator,
        gen_kwargs={
            "dataset": train_dataset.shuffle(
                buffer_size=SHUFFLE_BUFFER_SIZE, seed=seed
            )
        },
    )

    return tokenized_train, eval_dataset
