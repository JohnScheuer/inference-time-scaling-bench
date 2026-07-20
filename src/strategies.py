from src.metrics import parse_answer, exact_match, majority_vote, safe_mean


def build_direct_prompt(question: str):
    return (
        "Solve the problem. Return only the final result in the form:\n"
        "Answer: <integer>\n\n"
        f"Problem: {question}"
    )


def build_cot_prompt(question: str):
    return (
        "Solve the problem step by step. "
        "Show your reasoning clearly. "
        "After the reasoning, end with exactly:\n"
        "Answer: <integer>\n\n"
        f"Problem: {question}"
    )


# ── direct greedy ────────────────────────────────────────────────────────
def run_direct_greedy(gen, task, max_new_tokens):
    prompt = build_direct_prompt(task["question"])
    out = gen.generate_once(
        prompt_text=prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    parsed  = parse_answer(out["completion_text"])
    correct = exact_match(parsed, task["answer"])

    return {
        "strategy":                       "direct_greedy",
        "setting_type":                   "n",
        "setting_value":                  1,
        "n_generations":                  1,
        "selected_answer":                parsed,
        "selected_score":                 None,
        "vote_count":                     None,
        "parsed_ok":                      parsed is not None,
        "correct":                        bool(correct),
        "latency_ms":                     out["latency_ms"],
        "generated_tokens":               out["generated_tokens"],
        "avg_generated_tokens_per_sample": out["generated_tokens"],
        "completion_text":                out["completion_text"],
    }


# ── repeated sampling + majority vote (direct prompt) ────────────────────
def run_repeated_sampling_majority(gen, task, n, max_new_tokens, temperature, top_p):
    prompt  = build_direct_prompt(task["question"])
    samples = []

    for _ in range(n):
        out   = gen.generate_once(
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        score  = gen.score_completion(prompt, out["completion_ids"])
        parsed = parse_answer(out["completion_text"])
        samples.append({**out, "parsed": parsed, "mean_logprob": score["mean_logprob"]})

    parsed_answers = [s["parsed"] for s in samples]
    scores         = [s["mean_logprob"] for s in samples]
    selected, vote = majority_vote(parsed_answers, scores=scores)
    correct        = exact_match(selected, task["answer"])

    return {
        "strategy":                       "repeated_sampling_majority",
        "setting_type":                   "n",
        "setting_value":                  n,
        "n_generations":                  n,
        "selected_answer":                selected,
        "selected_score":                 None,
        "vote_count":                     vote,
        "parsed_ok":                      selected is not None,
        "correct":                        bool(correct),
        "latency_ms":                     sum(s["latency_ms"] for s in samples),
        "generated_tokens":               sum(s["generated_tokens"] for s in samples),
        "avg_generated_tokens_per_sample": safe_mean([s["generated_tokens"] for s in samples]),
        "completion_text":                "",
    }


# ── best-of-N by logprob (direct prompt) ─────────────────────────────────
def run_best_of_n_logprob(gen, task, n, max_new_tokens, temperature, top_p):
    prompt  = build_direct_prompt(task["question"])
    samples = []

    for _ in range(n):
        out   = gen.generate_once(
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        score  = gen.score_completion(prompt, out["completion_ids"])
        parsed = parse_answer(out["completion_text"])
        samples.append({**out, "parsed": parsed, "mean_logprob": score["mean_logprob"]})

    best     = max(samples, key=lambda s: s["mean_logprob"])
    selected = best["parsed"]
    correct  = exact_match(selected, task["answer"])

    return {
        "strategy":                       "best_of_n_logprob",
        "setting_type":                   "n",
        "setting_value":                  n,
        "n_generations":                  n,
        "selected_answer":                selected,
        "selected_score":                 best["mean_logprob"],
        "vote_count":                     None,
        "parsed_ok":                      selected is not None,
        "correct":                        bool(correct),
        "latency_ms":                     sum(s["latency_ms"] for s in samples),
        "generated_tokens":               sum(s["generated_tokens"] for s in samples),
        "avg_generated_tokens_per_sample": safe_mean([s["generated_tokens"] for s in samples]),
        "completion_text":                best["completion_text"],
    }


# ── CoT greedy (single trace) ─────────────────────────────────────────────
def run_cot_greedy(gen, task, max_new_tokens):
    prompt = build_cot_prompt(task["question"])
    out    = gen.generate_once(
        prompt_text=prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    parsed  = parse_answer(out["completion_text"])
    correct = exact_match(parsed, task["answer"])

    return {
        "strategy":                       "cot_greedy",
        "setting_type":                   "cot_max_new_tokens",
        "setting_value":                  max_new_tokens,
        "n_generations":                  1,
        "selected_answer":                parsed,
        "selected_score":                 None,
        "vote_count":                     None,
        "parsed_ok":                      parsed is not None,
        "correct":                        bool(correct),
        "latency_ms":                     out["latency_ms"],
        "generated_tokens":               out["generated_tokens"],
        "avg_generated_tokens_per_sample": out["generated_tokens"],
        "completion_text":                out["completion_text"],
    }


# ── CoT sampling + majority vote ─────────────────────────────────────────
def run_cot_sampling_majority(gen, task, n, max_new_tokens, temperature, top_p):
    """
    Generate N chain-of-thought traces, extract final answer from each,
    then majority vote. This is the standard self-consistency method.
    """
    prompt  = build_cot_prompt(task["question"])
    samples = []

    for _ in range(n):
        out    = gen.generate_once(
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        score  = gen.score_completion(prompt, out["completion_ids"])
        parsed = parse_answer(out["completion_text"])
        samples.append({**out, "parsed": parsed, "mean_logprob": score["mean_logprob"]})

    parsed_answers = [s["parsed"] for s in samples]
    scores         = [s["mean_logprob"] for s in samples]
    selected, vote = majority_vote(parsed_answers, scores=scores)
    correct        = exact_match(selected, task["answer"])

    return {
        "strategy":                       "cot_sampling_majority",
        "setting_type":                   "cot_n",
        "setting_value":                  n,
        "n_generations":                  n,
        "selected_answer":                selected,
        "selected_score":                 None,
        "vote_count":                     vote,
        "parsed_ok":                      selected is not None,
        "correct":                        bool(correct),
        "latency_ms":                     sum(s["latency_ms"] for s in samples),
        "generated_tokens":               sum(s["generated_tokens"] for s in samples),
        "avg_generated_tokens_per_sample": safe_mean([s["generated_tokens"] for s in samples]),
        "completion_text":                "",
    }


# ── CoT best-of-N by logprob ─────────────────────────────────────────────
def run_cot_best_of_n_logprob(gen, task, n, max_new_tokens, temperature, top_p):
    """
    Generate N CoT traces, rerank by mean logprob, select best.
    Contrasts with majority vote — tests whether model confidence
    correlates better with correctness in reasoning traces.
    """
    prompt  = build_cot_prompt(task["question"])
    samples = []

    for _ in range(n):
        out    = gen.generate_once(
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        score  = gen.score_completion(prompt, out["completion_ids"])
        parsed = parse_answer(out["completion_text"])
        samples.append({**out, "parsed": parsed, "mean_logprob": score["mean_logprob"]})

    best     = max(samples, key=lambda s: s["mean_logprob"])
    selected = best["parsed"]
    correct  = exact_match(selected, task["answer"])

    return {
        "strategy":                       "cot_best_of_n_logprob",
        "setting_type":                   "cot_n",
        "setting_value":                  n,
        "n_generations":                  n,
        "selected_answer":                selected,
        "selected_score":                 best["mean_logprob"],
        "vote_count":                     None,
        "parsed_ok":                      selected is not None,
        "correct":                        bool(correct),
        "latency_ms":                     sum(s["latency_ms"] for s in samples),
        "generated_tokens":               sum(s["generated_tokens"] for s in samples),
        "avg_generated_tokens_per_sample": safe_mean([s["generated_tokens"] for s in samples]),
        "completion_text":                best["completion_text"],
    }
