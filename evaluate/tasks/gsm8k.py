"""GSM8K evaluation - Grade School Math 8K problems."""

from typing import Dict, List, Optional

from vllm import LLM
from datasets import load_dataset
from transformers import AutoTokenizer

from evaluate.utils.utils import batch_generate, grade_answer, extract_last_boxed


def evaluate_gsm8k(
    model: LLM,
    tokenizer: AutoTokenizer,
    split: str = "train",
    apply_chat_template: bool = True,
    max_new_tokens: int = 1024,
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
    Evaluate model on GSM8K dataset.
    
    Args:
        model: The vLLM LLM model
        split: The split to evaluate on
        tokenizer: The tokenizer
        apply_chat_template: Whether to apply chat template
        max_new_tokens: Maximum tokens to generate
        min_tokens: Minimum tokens to generate before EOS can stop decoding
        temperature: Sampling temperature
        top_p: Top-p (nucleus) sampling parameter
        top_k: Top-k sampling parameter
        min_p: Minimum probability threshold for sampling
        presence_penalty: Presence penalty for repetition
        limit: Limit number of examples
        system_prompt: Optional system prompt to prepend to each question
        log_n_results: Number of results to log
        enable_thinking: Whether to enable thinking
    Returns:
        Dictionary with accuracy and detailed results
    """
    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    if selected_indices is not None:
        dataset = dataset.select(selected_indices)
    elif limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    questions = [item["question"] for item in dataset]
    ground_truth_answers = [item["answer"] for item in dataset]
    
    # Extract numeric answers from ground truth
    def extract_gt_answer(answer_text: str) -> str:
        # GSM8K answers are in format "#### 123" or just the number
        match = answer_text.split("####")
        if len(match) > 1:
            return match[-1].strip()
        return answer_text.strip()
    
    gt_answers = [extract_gt_answer(ans).replace(',', '') for ans in ground_truth_answers]
    
    print(f"Evaluating on {len(questions)} GSM8K problems...")
    
    # Generate responses
    formatted_problems, responses, token_counts = batch_generate(
        model=model,
        tokenizer=tokenizer,
        prompts=questions,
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
    
    for i, (response, gt_answer) in enumerate(zip(responses, gt_answers)):
        # Extract answer from response
        is_correct = grade_answer(response, gt_answer, extract=True, added_answer_extraction=True)
        extracted_answer = extract_last_boxed(response, added_answer_extraction=True)
        
        if is_correct:
            correct += 1
        
        results.append({
            "problem": questions[i],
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
