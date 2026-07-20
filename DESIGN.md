# DESIGN — inference-time-scaling-bench

**Author:** João Felipe De Souza
**Year:** 2026
**License:** MIT

---

## Motivation

OpenAI o1, DeepSeek-R1, and QwQ demonstrated that scaling compute at
inference time rather than only at training time improves reasoning quality.
But the cost is real and the tradeoffs are not obvious.

Several prior projects in this portfolio measure adjacent concerns:

- sampling-strategy-bench       — cost of different sampling configurations
- batched-speculative-decoding  — speedup via parallel token verification
- output-length-predictor-bench — output length is highly variable

None of them measure the central question of inference-time scaling:

> When you give the model more compute at inference time, how much quality
> do you get, and at what cost?

This benchmark answers that question systematically across three scaling
strategies, two model sizes, and six task types.

---

## Goals

1. Measure accuracy and latency cost for each inference-time scaling strategy
2. Identify the most compute-efficient strategy at each latency budget
3. Quantify diminishing returns as N or token budget increases
4. Compare depth (single long trace) vs diversity (N shorter traces)
5. Identify task types that resist inference-time scaling

---

## Non-Goals

- Does not measure factual recall, code generation, or open-ended tasks
- Does not tune temperature or top-p systematically
- Does not implement speculative decoding or batching
- Does not measure GPU memory usage

---

## Stack

- Model inference: Transformers (AutoModelForCausalLM)
- Scoring: teacher-forced logprob via forward pass
- Data: synthetic arithmetic tasks with exact integer answers
- Aggregation: Pandas
- Visualization: Matplotlib
- Hardware: NVIDIA RTX 2070 8GB
- Precision: float16

---

## Project Structure

    inference-time-scaling-bench/
    ├── src/
    │   ├── __init__.py
    │   ├── config.py       — models, strategies, budgets
    │   ├── tasks.py        — synthetic task generation
    │   ├── metrics.py      — answer parsing and voting
    │   ├── generator.py    — model loading and generation
    │   ├── strategies.py   — all inference-time scaling strategies
    │   ├── bench.py        — sweep orchestration
    │   └── analysis.py     — plots and summary tables
    ├── results/
    ├── plots/
    ├── run.py
    ├── SUMMARY.txt
    ├── DESIGN.md
    ├── LICENSE
    └── requirements.txt

---

## Task Design

### Why synthetic arithmetic tasks?

Synthetic tasks allow exact answer verification without a judge model or
human evaluation. Each task has a unique integer answer deterministically
derived from the task parameters, so correct and incorrect can be measured
precisely.

This is critical for a benchmark whose goal is to measure quality changes
across strategies. Ambiguous or open-ended evaluation would make strategy
comparison impossible.

### Six task types

    arithmetic_chain    — sequential operations: add, subtract, multiply
    inventory           — stock accounting with purchases and sales
    group_total         — rows times columns minus empty
    two_step_word       — give and receive type narrative
    comparison          — two parties perform operations, compare results
    conditional         — if remainder equals X then add Y else subtract Z

Task types were chosen to span a range of reasoning complexity. Conditional
tasks require branching logic and proved to be the hardest across all
strategies.

### 32 tasks, 5-6 per type

With 32 tasks, each correct or incorrect answer moves accuracy by 3.1
percentage points. This is sufficient to observe meaningful differences
across strategies while keeping the sweep tractable on a single GPU.

---

## Strategy Design

### direct_greedy

Baseline. Greedy decoding with a short direct-answer prompt. No reasoning
trace. Establishes the zero-compute reference point.

### repeated_sampling_majority

Samples N independent short answers from a direct-answer prompt.
Selects the most common answer via majority vote, with logprob as
tiebreaker.

This tests whether generating more independent samples from the same
limited reasoning space improves accuracy. Result: it does not, for
these task types.

### cot_greedy

Single chain-of-thought trace with a reasoning-oriented prompt.
Greedy decoding. Tested at 128, 256, and 512 max_new_tokens budgets.

This tests whether giving the model space to think improves accuracy
without any sampling diversity.

### cot_sampling_majority

Generates N CoT traces with sampling. Extracts the final answer from each.
Selects via majority vote (standard self-consistency from Wang et al. 2023).

This tests whether diverse reasoning traces improve over a single trace.

### cot_best_of_n_logprob

Generates N CoT traces with sampling. Selects the trace with the highest
mean logprob under the same model.

This tests whether the model's own confidence correlates with correctness
in reasoning traces.

---

## Evaluation Design

### Answer parsing

Answers are extracted by:
1. Looking for the pattern `Answer: <integer>` in the completion
2. If not found, taking the last integer in the completion

Parse rate is tracked separately from accuracy to detect format failures.

### Majority voting

The majority_vote function counts answer frequencies and selects the
most common. Ties are broken by mean logprob across samples that produced
the tied answer.

### Latency measurement

Latency is measured as wall-clock time with GPU synchronization before
and after each generate call. The latency_multiplier normalizes all
strategies against the direct_greedy baseline for the same model.

### Logprob scoring

Mean logprob of the completion under the generator model is computed via
a separate teacher-forced forward pass. This is used both for best-of-N
selection and as a tiebreaker in majority voting.

---

## Key Design Decisions

### Why integer-answer tasks?

Exact match is the only unambiguous quality metric that does not require
a judge model. For a benchmark focused on scaling tradeoffs rather than
absolute quality, exact match is sufficient and clean.

### Why 256 as the primary CoT budget?

Initial experiments showed that models stop generating useful reasoning at
around 170-180 tokens on these tasks. A budget of 256 provides enough
headroom without wasteful padding. Budget 512 was included to verify the
plateau and was confirmed to add no accuracy.

### Why not include temperature tuning?

Temperature is an additional dimension that would multiply the sweep size.
The benchmark uses a fixed temperature of 0.8 for all sampling strategies,
which is consistent with typical self-consistency literature settings.

### Why two model sizes?

The depth-vs-diversity finding depends on model size. With only one model,
the conclusion would be incomplete. The 0.5B and 1.5B sizes are different
enough to produce qualitatively distinct behavior while both fitting on
an 8GB GPU simultaneously when loaded sequentially.

---

## Limitations

1. Only arithmetic reasoning tasks
   Results may not generalize to factual recall, code, or open-ended
   generation where the quality landscape is very different.

2. Only Qwen2 family
   Both models share the same architecture and training data distribution.
   Findings about depth vs diversity may differ for other model families.

3. No adaptive budget
   The benchmark uses fixed token budgets. A system that detects the
   reasoning plateau and stops generation early would be more efficient.

4. Single temperature setting
   Self-consistency results are sensitive to temperature. Higher temperature
   may improve diversity at the cost of coherence.

5. No batching
   All measurements are single-sequence. Batching multiple samples in
   parallel would change the latency profile of sampling strategies.

---

## Reproduction

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python run.py

Runtime: approximately 3-4 hours on an RTX 2070 for the full sweep
(2 models, 32 tasks, all strategies).

---

## Connection to Related Projects

    sampling-strategy-bench       -> sampling without CoT is near-useless
    output-length-predictor-bench -> models stop at 170-180 tokens not 256+
    batched-speculative-decoding  -> CoT sequences benefit from speculation
    slo-aware-autoscaling-sim     -> 10x latency multiplier needs 10x capacity
    sharegpt-workload-bench       -> real workloads rarely use CoT today

---

## Recommended Next Steps

1. Add tasks requiring factual recall or symbolic reasoning to test
   whether the conditional-task ceiling generalizes to other hard types

2. Implement adaptive token budget that stops at the reasoning plateau
   to measure actual efficiency gain

3. Measure the effect of temperature on self-consistency diversity
   and accuracy for both models

4. Test with a larger model such as Qwen2-7B where reasoning capacity
   may change the depth-vs-diversity tradeoff significantly

5. Combine CoT with speculative decoding to measure whether the latency
   cost of long reasoning traces can be partially recovered
