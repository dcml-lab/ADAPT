"""AIME evaluation - American Invitational Mathematics Examination."""

from typing import Dict, List, Optional

from vllm import LLM
from datasets import load_dataset
from transformers import AutoTokenizer

from evaluate.utils.utils import batch_generate, grade_answer, extract_last_boxed


def evaluate_aime(
    model: LLM,
    tokenizer: AutoTokenizer,
    split: str = "train",
    apply_chat_template: bool = True,
    max_new_tokens: int = 2048,
    min_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    limit: Optional[int] = None,
    system_prompt: Optional[str] = None,
    log_n_results: int = 100,
    enable_thinking: bool = True,
    seed: Optional[int] = None,
    selected_indices: Optional[List[int]] = None,
) -> Dict:
    """
    Evaluate model on AIME dataset.
    
    Note: AIME dataset may need to be loaded from a specific source.
    This implementation assumes it's available via HuggingFace datasets.
    
    Args:
        model: The vLLM LLM model
        tokenizer: The tokenizer
        split: The split to evaluate on
        apply_chat_template: Whether to apply chat template
        max_new_tokens: Maximum tokens to generate
        min_tokens: Minimum tokens to generate before EOS can stop decoding
        temperature: Sampling temperature
        top_p: Top-p (nucleus) sampling parameter
        top_k: Top-k sampling parameter
        min_p: Minimum probability threshold for sampling
        presence_penalty: Presence penalty for repetition
        limit: Limit number of examples
        system_prompt: Optional system prompt to prepend to each problem
        log_n_results: Number of results to log
        enable_thinking: Whether to enable thinking 
    Returns:
        Dictionary with accuracy and detailed results
    """
    print("Loading AIME dataset...")
    
    # Load AIME dataset 
    dataset = load_dataset("AI-MO/aimo-validation-aime", split="train")
    
    if selected_indices is not None:
        dataset = dataset.select(selected_indices)
    elif limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    # Extract problems and answers
    problems = [item["problem"] for item in dataset]
    ground_truth_answers = [item["answer"] for item in dataset]
    
    print(f"Evaluating on {len(problems)} AIME problems...")
    
    # Generate responses
    formatted_problems, responses, token_counts = batch_generate(
        model=model,
        tokenizer=tokenizer,
        prompts=problems,
        apply_chat_template=apply_chat_template,
        max_new_tokens=max_new_tokens,
        min_tokens=min_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        seed=seed,
    )

    total_tokens_generated = sum(token_counts)

    # Evaluate answers
    correct = 0
    results = []
    
    for i, (response, gt_answer) in enumerate(zip(responses, ground_truth_answers)):
        # Extract answer from response
        is_correct = grade_answer(response, gt_answer, extract=True, added_answer_extraction=True)
        extracted_answer = extract_last_boxed(response, added_answer_extraction=True)
        
        if is_correct:
            correct += 1
        
        results.append({
            "problem": problems[i],
            "formatted_problem": formatted_problems[i],
            "ground_truth": gt_answer,
            "raw_response": response,
            "extracted_answer": extracted_answer.strip(),
            "correct": is_correct,
        })
    
    accuracy = correct / len(results) if results else 0.0
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(results),
        "total_tokens_generated": total_tokens_generated,
        "samples": results[:min(log_n_results, len(results))],
    }
