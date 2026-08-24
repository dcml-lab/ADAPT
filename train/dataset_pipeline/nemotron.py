import atexit
import os
import shutil
import tempfile
from typing import Any, Dict

from datasets import load_dataset
from transformers import PreTrainedTokenizer

HF_DATASET = "nvidia/Llama-Nemotron-Post-Training-Dataset"
HF_CONFIG = "SFT"

# Skipped for reproducibility with the paper runs; does not affect functionality.
SKIP_EXAMPLES = 50_000
EVAL_EXAMPLES = 512
SHUFFLE_BUFFER_SIZE = 100_000
FILTER_BATCH_SIZE = 10_000

# The two math files differ in which side of the `reasoning` column they hold, so
# each variant has to name its file rather than share one split. The `math` split
# resolves to math_v1.1.jsonl, which is entirely reasoning="on"; the v1 file is
# entirely reasoning="off". Filtering the `math` split for "off" yields nothing.
#
# `reasoning` is still filtered on so a file that does mix the two stays correct,
# and `enable_thinking` renders the chat template to match the responses.
VARIANTS = {
    "thinking": {
        "split": "math",
        "data_files": None,
        "reasoning": "on",
        "enable_thinking": True,
    },
    "thinking_off": {
        "split": "train",
        "data_files": "SFT/math/math_v1.jsonl",
        "reasoning": "off",
        "enable_thinking": False,
    },
}


def tokenize_instruction_following(
    example: Dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    padding_strategy: str = "max_length",
    truncate: bool = True,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize an instruction-following example, masking the prompt from the loss.

    Args:
        example: Must have ``input`` (list of ``{"role", "content"}`` dicts) and
            ``output`` (the assistant response).
        tokenizer: Tokenizer instance.
        max_length: Maximum sequence length.
        padding_strategy: Padding strategy to apply.
        truncate: If True, truncate to ``max_length``. If False, examples longer
            than ``max_length`` are dropped instead (returned as ``{}``), so that
            responses are never cut off mid-trace.
        enable_thinking: Passed to the chat template.

    Returns:
        ``input_ids``, ``attention_mask``, and ``labels``, where prompt and
        padding positions are set to -100. Empty dict if the example was dropped.
    """
    user_content = (
        example["input"][0]["content"]
        if isinstance(example["input"], list) and example["input"]
        else ""
    )
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": example["output"]},
    ]

    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )

    tokenized = tokenizer(
        formatted_text,
        truncation=truncate,
        padding=padding_strategy if truncate else False,
        max_length=max_length if truncate else None,
        return_tensors=None,
    )

    if not truncate:
        if len(tokenized["input_ids"]) > max_length:
            return {}
        if padding_strategy == "max_length":
            pad_len = max_length - len(tokenized["input_ids"])
            pad_ids = [tokenizer.pad_token_id] * pad_len
            pad_mask = [0] * pad_len
            if tokenizer.padding_side == "left":
                tokenized["input_ids"] = pad_ids + tokenized["input_ids"]
                tokenized["attention_mask"] = pad_mask + tokenized["attention_mask"]
            else:
                tokenized["input_ids"] += pad_ids
                tokenized["attention_mask"] += pad_mask

    labels = tokenized["input_ids"].copy()

    # Mask the prompt by re-rendering it alone and masking that many tokens.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_length = len(
        tokenizer(prompt_text, truncation=False, add_special_tokens=True)["input_ids"]
    )
    for i in range(min(prompt_length, len(labels))):
        labels[i] = -100

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    labels = [-100 if label == pad_token_id else label for label in labels]

    tokenized["labels"] = labels
    return tokenized


def _load_nemotron_split(split: str, data_files):
    """
    Stream the Nemotron math data for one variant.

    Defaults to the Hugging Face hub. Set ``ADAPT_NEMOTRON_JSONL`` to a local
    JSONL dump to use that instead; it is copied to a process-local temp file so
    concurrent runs do not contend over the same handle.
    """
    local_jsonl = os.environ.get("ADAPT_NEMOTRON_JSONL")
    if local_jsonl:
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jsonl", prefix="nemotron_")
        os.close(tmp_fd)
        shutil.copy2(local_jsonl, tmp_path)
        atexit.register(lambda p=tmp_path: os.path.exists(p) and os.remove(p))
        return load_dataset("json", data_files=tmp_path, split="train", streaming=True)

    if data_files is not None:
        return load_dataset(
            HF_DATASET, data_files=data_files, split=split, streaming=True
        )
    return load_dataset(HF_DATASET, name=HF_CONFIG, split=split, streaming=True)


def prepare_nemotron(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    seed: int,
    padding_strategy: str = "max_length",
    variant: str = "thinking",
):
    """
    Stream the Nemotron math data for instruction distillation.

    Args:
        tokenizer: Tokenizer instance.
        max_length: Maximum sequence length.
        seed: Shuffle seed.
        padding_strategy: Padding strategy to apply.
        variant: ``"thinking"`` keeps reasoning traces; ``"thinking_off"`` keeps
            direct answers. See ``VARIANTS``.

    Returns:
        ``(tokenized_train, eval_dataset)``.
    """
    if variant not in VARIANTS:
        raise ValueError(
            f"Unknown Nemotron variant {variant!r}; expected one of {sorted(VARIANTS)}"
        )
    config = VARIANTS[variant]
    reasoning = config["reasoning"]
    enable_thinking = config["enable_thinking"]

    train_dataset = _load_nemotron_split(config["split"], config["data_files"])
    test = train_dataset.take(EVAL_EXAMPLES)

    def keep_reasoning(batch):
        return [r == reasoning for r in batch["reasoning"]]

    train_dataset = train_dataset.filter(
        keep_reasoning, batched=True, batch_size=FILTER_BATCH_SIZE
    )

    # A silently empty stream would starve training instead of failing, so
    # confirm the filter matches something before going further.
    if next(iter(train_dataset.take(1)), None) is None:
        raise ValueError(
            f"Nemotron variant {variant!r} matched no examples with "
            f"reasoning=={reasoning!r}. Check that the data source holds that "
            f"side of the `reasoning` column."
        )

    train_dataset = train_dataset.skip(SKIP_EXAMPLES)

    def tokenize(example, truncate):
        return tokenize_instruction_following(
            example,
            tokenizer,
            max_length,
            padding_strategy,
            truncate=truncate,
            enable_thinking=enable_thinking,
        )

    tokenized_train = (
        train_dataset.shuffle(buffer_size=SHUFFLE_BUFFER_SIZE, seed=seed)
        .map(lambda x: tokenize(x, truncate=False), batched=False)
        .filter(lambda x: "input_ids" in x)  # drop over-length examples
    )
    eval_dataset = test.map(lambda x: tokenize(x, truncate=True), batched=False)

    return tokenized_train, eval_dataset
