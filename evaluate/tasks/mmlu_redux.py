"""MMLU evaluation - Massive Multitask Language Understanding."""

import random
from typing import Any, Dict, List, Optional

from vllm import LLM
from datasets import load_dataset
from transformers import AutoTokenizer

from evaluate.utils.utils import batch_generate, grade_answer, multiple_choice_num_to_letter, extract_last_boxed


def evaluate_mmlu_redux(
    model: LLM,
    tokenizer: AutoTokenizer,
    split: str = "test",
    apply_chat_template: bool = True,
    max_new_tokens: int = 10,
    min_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    limit: Optional[int] = None,
    subjects: Optional[List[str]] = None,
    total_limit: Optional[int] = None,
    selected_examples: Optional[List[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
    log_n_results: int = 100,
    enable_thinking: bool = True,
    seed: Optional[int] = None,
) -> Dict:
    """
    Evaluate model on MMLU-Redux-2.0 dataset (multiple choice questions).
    Only processes entries with error_type == "ok" for each split.
    
    Args:
        model: The vLLM LLM model
        tokenizer: The tokenizer
        split: The split to evaluate on
        apply_chat_template: Whether to apply chat template
        max_new_tokens: Maximum tokens to generate (should be small for MC)
        min_tokens: Minimum tokens to generate before EOS can stop decoding
        temperature: Sampling temperature
        limit: Limit number of examples per subject
        subjects: List of subjects to evaluate on (None = all)
        total_limit: Deterministically sample this many examples across all subjects.
        selected_examples: Explicit examples to evaluate, as
            [{"subject": str, "index": int}], where index is relative to the
            filtered subject dataset.
        system_prompt: Optional system prompt to prepend to each question
        log_n_results: Number of results to log
        enable_thinking: Whether to enable thinking
    Returns:
        Dictionary with accuracy and detailed results
    """
    print("Loading MMLU-Redux-2.0 dataset...")
    
    # MMLU-Redux has multiple subjects
    if subjects is None:
        subjects = [
            "abstract_algebra", "anatomy", "astronomy", "business_ethics",
            "clinical_knowledge", "college_biology", "college_chemistry",
            "college_computer_science", "college_mathematics", "college_physics",
            "computer_security", "conceptual_physics", "econometrics",
            "electrical_engineering", "elementary_mathematics", "formal_logic",
            "global_facts", "high_school_biology", "high_school_chemistry",
            "high_school_computer_science", "high_school_european_history",
            "high_school_geography", "high_school_government_and_politics",
            "high_school_macroeconomics", "high_school_mathematics",
            "high_school_microeconomics", "high_school_physics",
            "high_school_psychology", "high_school_statistics",
            "high_school_us_history", "high_school_world_history",
            "human_aging", "human_sexuality", "international_law",
            "jurisprudence", "logical_fallacies", "machine_learning",
            "management", "marketing", "medical_genetics", "miscellaneous",
            "moral_disputes", "moral_scenarios", "nutrition", "philosophy",
            "prehistory", "professional_accounting", "professional_law",
            "professional_medicine", "professional_psychology",
            "public_relations", "security_studies", "sociology", "us_foreign_policy",
            "virology", "world_religions"
        ]

    selected_by_subject = None
    if selected_examples is not None:
        selected_by_subject = {}
        ordered_subjects = []
        for ex in selected_examples:
            subject = str(ex["subject"])
            selected_by_subject.setdefault(subject, []).append(int(ex["index"]))
            if subject not in ordered_subjects:
                ordered_subjects.append(subject)
        subjects = ordered_subjects
    elif total_limit is not None:
        rng = random.Random(seed if seed is not None else 0)
        pool = []
        for subject in subjects:
            dataset = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subject, split="test")
            dataset = dataset.filter(lambda example: example.get("error_type") == "ok")
            pool.extend({"subject": subject, "index": idx} for idx in range(len(dataset)))
        k = min(total_limit, len(pool))
        selected = rng.sample(pool, k)
        selected_by_subject = {}
        for ex in selected:
            selected_by_subject.setdefault(ex["subject"], []).append(ex["index"])
        subjects = [subject for subject in subjects if subject in selected_by_subject]
    
    all_results = {}
    total_correct = 0
    total_questions = 0
    total_tokens_generated = 0

    for subject in subjects:
        try:
            print(f"Evaluating MMLU-Redux-2.0 subject: {subject}...")
            dataset = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subject, split="test")
            
            # Filter to only keep entries with error_type == "ok"
            dataset = dataset.filter(lambda example: example.get("error_type") == "ok")
            
            if selected_by_subject is not None:
                indices = selected_by_subject.get(subject, [])
                if not indices:
                    continue
                dataset = dataset.select(indices)
            elif limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            problems = []
            correct_answers = []
            
            for item in dataset:
                problem = item["question"]
                choices = item["choices"]
                correct_answer = multiple_choice_num_to_letter(item["answer"])
                
                # Format as multiple choice question
                input_prompt = f"{problem.strip()}\nA. {choices[0].strip()}\nB. {choices[1].strip()}\nC. {choices[2].strip()}\nD. {choices[3].strip()}\nAnswer:"
                
                problems.append(input_prompt)
                correct_answers.append(correct_answer)
            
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

            subject_tokens = sum(token_counts)

            # Evaluate
            subject_correct = 0
            subject_results = []
            
            for i, (response, correct_answer) in enumerate(zip(responses, correct_answers)):
                is_correct = grade_answer(response, correct_answer, extract=True, added_answer_extraction=True)
                extracted_answer = extract_last_boxed(response, added_answer_extraction=True)
                if is_correct:
                    subject_correct += 1
                    total_correct += 1
                total_questions += 1
                
                subject_results.append({
                    "problem": problems[i],
                    "formatted_problem": formatted_problems[i],
                    "ground_truth": correct_answer,
                    "raw_response": response,
                    "extracted_answer": extracted_answer.strip(),
                    "correct": is_correct,
                })
            
            subject_accuracy = subject_correct / len(subject_results) if subject_results else 0.0
            total_tokens_generated += subject_tokens

            all_results[subject] = {
                "accuracy": subject_accuracy,
                "correct": subject_correct,
                "total": len(subject_results),
                "total_tokens_generated": subject_tokens,
                "samples": subject_results[:min(log_n_results, len(subject_results))],
            }

            print(f"{subject}: {subject_accuracy:.4f} ({subject_correct}/{len(subject_results)})")
            
        except Exception as e:
            print(f"Error evaluating {subject}: {e}")
            all_results[subject] = {"error": str(e)}
    
    overall_accuracy = total_correct / total_questions if total_questions > 0 else 0.0
    
    return {
        "accuracy": overall_accuracy,
        "correct": total_correct,
        "total": total_questions,
        "total_tokens_generated": total_tokens_generated,
        "by_subject": all_results,
    }
