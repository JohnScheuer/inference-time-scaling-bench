import pandas as pd
from src.config import (
    MODELS, MAX_TASKS, RANDOM_SEED,
    N_VALUES, COT_N_VALUES,
    TEMPERATURE, TOP_P,
    DIRECT_MAX_NEW_TOKENS, COT_MAX_NEW_TOKENS,
)
from src.tasks import build_tasks
from src.generator import InferenceScalingGenerator
from src.strategies import (
    run_direct_greedy,
    run_repeated_sampling_majority,
    run_cot_greedy,
    run_cot_sampling_majority,
    run_cot_best_of_n_logprob,
)


def run_bench():
    tasks = build_tasks(max_tasks=MAX_TASKS, seed=RANDOM_SEED)
    rows  = []

    for model_name in MODELS:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")

        gen = InferenceScalingGenerator(model_name)

        for task in tasks:
            tid = task["task_id"]
            print(
                f"  task {tid:02d}/{len(tasks)-1:02d}"
                f"  type={task['task_type']}"
                f"  answer={task['answer']}",
                flush=True,
            )

            base = {
                "model":       model_name,
                "task_id":     task["task_id"],
                "task_type":   task["task_type"],
                "gold_answer": task["answer"],
            }

            # ── direct greedy baseline ──────────────────────────────
            row = run_direct_greedy(gen, task, DIRECT_MAX_NEW_TOKENS)
            rows.append({**base, **row})
            print(
                f"    direct_greedy          "
                f"correct={row['correct']}  "
                f"ans={row['selected_answer']}  "
                f"tok={row['generated_tokens']}  "
                f"ms={row['latency_ms']:.0f}"
            )

            # ── repeated sampling majority (direct prompt) ───────────
            for n in N_VALUES:
                if n == 1:
                    continue
                row = run_repeated_sampling_majority(
                    gen=gen, task=task, n=n,
                    max_new_tokens=DIRECT_MAX_NEW_TOKENS,
                    temperature=TEMPERATURE, top_p=TOP_P,
                )
                rows.append({**base, **row})

            # ── CoT greedy (single trace, multiple budgets) ──────────
            for budget in COT_MAX_NEW_TOKENS:
                row = run_cot_greedy(gen, task, budget)
                rows.append({**base, **row})
                print(
                    f"    cot_greedy_{budget:<6}      "
                    f"correct={row['correct']}  "
                    f"ans={row['selected_answer']}  "
                    f"tok={row['generated_tokens']}  "
                    f"ms={row['latency_ms']:.0f}"
                )

            # ── CoT self-consistency (majority vote) ─────────────────
            for n in COT_N_VALUES:
                row = run_cot_sampling_majority(
                    gen=gen, task=task, n=n,
                    max_new_tokens=COT_MAX_NEW_TOKENS[1],  # 256 per trace
                    temperature=TEMPERATURE, top_p=TOP_P,
                )
                rows.append({**base, **row})
                print(
                    f"    cot_majority_n={n}        "
                    f"correct={row['correct']}  "
                    f"ans={row['selected_answer']}  "
                    f"tok={row['generated_tokens']}  "
                    f"ms={row['latency_ms']:.0f}"
                )

            # ── CoT best-of-N by logprob ─────────────────────────────
            for n in COT_N_VALUES:
                row = run_cot_best_of_n_logprob(
                    gen=gen, task=task, n=n,
                    max_new_tokens=COT_MAX_NEW_TOKENS[1],  # 256 per trace
                    temperature=TEMPERATURE, top_p=TOP_P,
                )
                rows.append({**base, **row})

        gen.cleanup()

    df = pd.DataFrame(rows)
    df.to_csv("results/runs.csv", index=False)

    summary = (
        df.groupby(["model", "strategy", "setting_type", "setting_value"])
          .agg(
              n_tasks=("task_id", "count"),
              accuracy=("correct", "mean"),
              parse_rate=("parsed_ok", "mean"),
              latency_ms=("latency_ms", "mean"),
              generated_tokens=("generated_tokens", "mean"),
              avg_generated_tokens_per_sample=(
                  "avg_generated_tokens_per_sample", "mean"
              ),
          )
          .reset_index()
    )

    # Per task_type accuracy
    per_type = (
        df.groupby(["model", "strategy", "setting_type", "setting_value", "task_type"])
          .agg(accuracy=("correct", "mean"), n=("task_id", "count"))
          .reset_index()
    )

    summary.to_csv("results/summary.csv",   index=False)
    per_type.to_csv("results/per_type.csv", index=False)

    print("\nSaved: results/runs.csv")
    print("Saved: results/summary.csv")
    print("Saved: results/per_type.csv")

    return {"runs": df, "summary": summary, "per_type": per_type}
