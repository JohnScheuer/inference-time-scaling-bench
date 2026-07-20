import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

_STALE = [
    "02_cot_accuracy_vs_tokens.png",
    "03_accuracy_vs_latency_multiplier.png",
    "04_accuracy_vs_token_multiplier.png",
]
for _s in _STALE:
    p = PLOTS / _s
    if p.exists():
        p.unlink()

COLORS = {
    "direct_greedy":              "#1f77b4",
    "repeated_sampling_majority": "#2ca02c",
    "cot_greedy":                 "#9467bd",
    "cot_sampling_majority":      "#ff7f0e",
    "cot_best_of_n_logprob":      "#8c564b",
}
MARKERS = {
    "direct_greedy":              "x",
    "repeated_sampling_majority": "o",
    "cot_greedy":                 "^",
    "cot_sampling_majority":      "D",
    "cot_best_of_n_logprob":      "P",
}
STRATEGY_ORDER = [
    "direct_greedy",
    "repeated_sampling_majority",
    "cot_greedy",
    "cot_sampling_majority",
    "cot_best_of_n_logprob",
]


def _save(fig, name):
    path = PLOTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {path}")


def _enrich(summary):
    baseline = (
        summary[summary["strategy"] == "direct_greedy"]
        [["model", "latency_ms", "generated_tokens", "accuracy"]]
        .rename(columns={
            "latency_ms":       "baseline_latency_ms",
            "generated_tokens": "baseline_generated_tokens",
            "accuracy":         "baseline_accuracy",
        })
    )
    e = summary.merge(baseline, on="model", how="left")
    e["latency_multiplier"] = e["latency_ms"] / e["baseline_latency_ms"]
    e["token_multiplier"]   = e["generated_tokens"] / e["baseline_generated_tokens"]
    e["acc_per_lat_x"]      = e["accuracy"] / e["latency_multiplier"].clip(lower=1e-6)
    return e


def plot_accuracy_vs_n(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]

        for strat in ["repeated_sampling_majority",
                      "cot_sampling_majority", "cot_best_of_n_logprob"]:
            s = sub[sub["strategy"] == strat].sort_values("setting_value")
            if s.empty:
                continue
            ax.plot(
                s["setting_value"], s["accuracy"],
                marker=MARKERS[strat], color=COLORS[strat],
                linewidth=2, markersize=6, label=strat,
            )

        direct = sub[sub["strategy"] == "direct_greedy"]
        if not direct.empty:
            ax.axhline(direct["accuracy"].iloc[0], color=COLORS["direct_greedy"],
                       linestyle="--", label="direct_greedy")

        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("N")
        ax.set_ylabel("accuracy")
        ax.set_xticks([2, 4, 8])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("Accuracy vs N — sampling strategies", fontsize=13)
    plt.tight_layout()
    _save(fig, "01_accuracy_vs_n.png")


def plot_cot_depth(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]
        s   = sub[sub["strategy"] == "cot_greedy"].sort_values("setting_value")
        if not s.empty:
            ax.plot(s["setting_value"], s["accuracy"],
                    marker=MARKERS["cot_greedy"], color=COLORS["cot_greedy"],
                    linewidth=2, markersize=7, label="cot_greedy")
            for _, row in s.iterrows():
                ax.annotate(
                    f"{row['accuracy']:.2f}",
                    (row["setting_value"], row["accuracy"]),
                    textcoords="offset points", xytext=(0, 8), fontsize=8,
                )

        direct = sub[sub["strategy"] == "direct_greedy"]
        if not direct.empty:
            ax.axhline(direct["accuracy"].iloc[0], color=COLORS["direct_greedy"],
                       linestyle="--", label="direct_greedy")

        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("max_new_tokens budget")
        ax.set_ylabel("accuracy")
        ax.set_xticks([128, 256, 512])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("CoT greedy: accuracy vs token budget (depth)", fontsize=13)
    plt.tight_layout()
    _save(fig, "02_cot_depth.png")


def plot_frontier_latency(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]
        for strat in STRATEGY_ORDER:
            s = sub[sub["strategy"] == strat].sort_values("latency_multiplier")
            if s.empty:
                continue
            ax.plot(s["latency_multiplier"], s["accuracy"],
                    marker=MARKERS[strat], color=COLORS[strat],
                    linewidth=2, markersize=5, label=strat, alpha=0.85)

        ax.axvline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("latency multiplier vs direct baseline")
        ax.set_ylabel("accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("Inference-time scaling frontier: accuracy vs latency", fontsize=13)
    plt.tight_layout()
    _save(fig, "03_frontier_latency.png")


def plot_frontier_tokens(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]
        for strat in STRATEGY_ORDER:
            s = sub[sub["strategy"] == strat].sort_values("token_multiplier")
            if s.empty:
                continue
            ax.plot(s["token_multiplier"], s["accuracy"],
                    marker=MARKERS[strat], color=COLORS[strat],
                    linewidth=2, markersize=5, label=strat, alpha=0.85)

        ax.axvline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("generated token multiplier vs baseline")
        ax.set_ylabel("accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("Inference-time scaling frontier: accuracy vs tokens", fontsize=13)
    plt.tight_layout()
    _save(fig, "04_frontier_tokens.png")


def plot_self_consistency(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]
        for strat in ["cot_sampling_majority", "cot_best_of_n_logprob"]:
            s = sub[sub["strategy"] == strat].sort_values("setting_value")
            if s.empty:
                continue
            ax.plot(s["setting_value"], s["accuracy"],
                    marker=MARKERS[strat], color=COLORS[strat],
                    linewidth=2, markersize=6, label=strat)

        cot_256 = sub[(sub["strategy"] == "cot_greedy") & (sub["setting_value"] == 256)]
        if not cot_256.empty:
            ax.axhline(cot_256["accuracy"].iloc[0], color=COLORS["cot_greedy"],
                       linestyle=":", label="cot_greedy_256 (single trace)")

        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("N CoT traces")
        ax.set_ylabel("accuracy")
        ax.set_xticks([2, 4, 8])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Self-consistency: majority vote vs logprob reranking\nvs single CoT-256 trace", fontsize=13)
    plt.tight_layout()
    _save(fig, "05_self_consistency.png")


def plot_efficiency(enriched):
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]
        for strat in STRATEGY_ORDER:
            s = sub[(sub["strategy"] == strat) & (sub["accuracy"] > 0)].sort_values("latency_multiplier")
            if s.empty:
                continue
            ax.plot(s["latency_multiplier"], s["acc_per_lat_x"],
                    marker=MARKERS[strat], color=COLORS[strat],
                    linewidth=2, markersize=5, label=strat, alpha=0.85)

        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("latency multiplier vs baseline")
        ax.set_ylabel("accuracy / latency_multiplier")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("Efficiency: accuracy per unit of inference compute", fontsize=13)
    plt.tight_layout()
    _save(fig, "06_efficiency.png")


def plot_per_task_type(per_type):
    """
    Accuracy per task_type for direct_greedy vs cot_greedy_256
    vs cot_sampling_majority_n4.
    """
    models     = sorted(per_type["model"].unique())
    task_types = sorted(per_type["task_type"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(9 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    x      = np.arange(len(task_types))
    width  = 0.25
    strats = [
        ("direct_greedy",         "n",                 1,   "direct_greedy"),
        ("cot_greedy",            "cot_max_new_tokens", 256, "cot_greedy_256"),
        ("cot_sampling_majority", "cot_n",              4,   "cot_majority_n4"),
    ]

    for ax, model in zip(axes, models):
        sub = per_type[per_type["model"] == model]
        for i, (strat, stype, sval, label) in enumerate(strats):
            accs = []
            for tt in task_types:
                row = sub[
                    (sub["strategy"] == strat) &
                    (sub["setting_type"] == stype) &
                    (sub["setting_value"] == sval) &
                    (sub["task_type"] == tt)
                ]
                accs.append(float(row["accuracy"].iloc[0]) if not row.empty else 0.0)

            ax.bar(x + (i - 1) * width, accs, width=width,
                   label=label, color=list(COLORS.values())[i], alpha=0.85)

        ax.set_title(model.split("/")[-1])
        ax.set_xticks(x)
        ax.set_xticklabels(task_types, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Accuracy per task type: direct vs CoT-256 vs CoT-majority-N=4", fontsize=13)
    plt.tight_layout()
    _save(fig, "07_per_task_type.png")


def plot_depth_vs_diversity(enriched):
    """
    Core comparison: same token budget, depth (single long trace)
    vs diversity (N shorter traces).
    """
    models = sorted(enriched["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = enriched[enriched["model"] == model]

        # depth curve: cot_greedy at 128, 256, 512
        depth = sub[sub["strategy"] == "cot_greedy"].sort_values("token_multiplier")
        if not depth.empty:
            ax.plot(depth["token_multiplier"], depth["accuracy"],
                    marker=MARKERS["cot_greedy"], color=COLORS["cot_greedy"],
                    linewidth=2, markersize=7, label="depth (cot_greedy)")

        # diversity curve: cot_sampling_majority at N=2,4,8
        div = sub[sub["strategy"] == "cot_sampling_majority"].sort_values("token_multiplier")
        if not div.empty:
            ax.plot(div["token_multiplier"], div["accuracy"],
                    marker=MARKERS["cot_sampling_majority"],
                    color=COLORS["cot_sampling_majority"],
                    linewidth=2, markersize=7, label="diversity (cot_majority)")

        # cot_best_of_n
        bon = sub[sub["strategy"] == "cot_best_of_n_logprob"].sort_values("token_multiplier")
        if not bon.empty:
            ax.plot(bon["token_multiplier"], bon["accuracy"],
                    marker=MARKERS["cot_best_of_n_logprob"],
                    color=COLORS["cot_best_of_n_logprob"],
                    linewidth=2, markersize=7, label="diversity (cot_bon)")

        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("token multiplier vs baseline")
        ax.set_ylabel("accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Depth vs Diversity: single long trace vs N shorter traces\n(same x-axis = same token budget)", fontsize=13)
    plt.tight_layout()
    _save(fig, "08_depth_vs_diversity.png")


def _print_summary(enriched, per_type):
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)

    cols = [
        "strategy", "setting_value",
        "accuracy", "latency_ms",
        "generated_tokens", "latency_multiplier",
        "token_multiplier", "acc_per_lat_x",
    ]

    for model in sorted(enriched["model"].unique()):
        print(f"\n=== {model.split('/')[-1]} ===")
        sub = enriched[enriched["model"] == model][cols].sort_values(["strategy", "setting_value"])
        print(sub.to_string(index=False))

    print("\n=== Best strategy per model at each latency budget ===")
    budgets = [(1.5, 3.5, "~2x"), (3.5, 7.0, "~5x"), (7.0, 15.0, "~10x"),
               (15.0, 35.0, "~20x"), (35.0, 80.0, "~50x+")]
    for model in sorted(enriched["model"].unique()):
        print(f"\n  {model.split('/')[-1]}:")
        for lo, hi, label in budgets:
            sub = enriched[
                (enriched["model"] == model) &
                (enriched["latency_multiplier"] >= lo) &
                (enriched["latency_multiplier"] <= hi)
            ].sort_values("accuracy", ascending=False)
            if sub.empty:
                continue
            best = sub.iloc[0]
            print(
                f"    {label:6s}  best={best['strategy']:<30}"
                f"  N={best['setting_value']}  "
                f"acc={best['accuracy']:.3f}  "
                f"lat_x={best['latency_multiplier']:.1f}"
            )

    print("\n=== Depth vs Diversity at matched token budget ===")
    for model in sorted(enriched["model"].unique()):
        sub = enriched[enriched["model"] == model]
        print(f"\n  {model.split('/')[-1]}:")

        pairs = [
            ("cot_greedy",            "cot_max_new_tokens", 256,
             "cot_sampling_majority", "cot_n",              2),
            ("cot_greedy",            "cot_max_new_tokens", 512,
             "cot_sampling_majority", "cot_n",              4),
        ]

        for s1, t1, v1, s2, t2, v2 in pairs:
            r1 = sub[(sub["strategy"] == s1) & (sub["setting_value"] == v1)]
            r2 = sub[(sub["strategy"] == s2) & (sub["setting_value"] == v2)]
            if r1.empty or r2.empty:
                continue
            r1, r2 = r1.iloc[0], r2.iloc[0]
            print(
                f"    {s1}_{v1}   "
                f"acc={r1['accuracy']:.3f}  tok_x={r1['token_multiplier']:.1f}"
            )
            print(
                f"    {s2}_n={v2}  "
                f"acc={r2['accuracy']:.3f}  tok_x={r2['token_multiplier']:.1f}"
            )
            winner = s1 if r1["accuracy"] >= r2["accuracy"] else s2
            print(f"    → winner: {winner}")
            print()

    print("\n=== Diminishing returns (cot_sampling_majority) ===")
    for model in sorted(enriched["model"].unique()):
        sub = enriched[
            (enriched["model"] == model) &
            (enriched["strategy"] == "cot_sampling_majority")
        ].sort_values("setting_value")
        print(f"\n  {model.split('/')[-1]}:")
        prev = None
        for _, row in sub.iterrows():
            delta = "" if prev is None else f"  delta=+{row['accuracy']-prev:.3f}"
            print(
                f"    N={int(row['setting_value'])}  "
                f"acc={row['accuracy']:.3f}  "
                f"lat_x={row['latency_multiplier']:.1f}{delta}"
            )
            prev = row["accuracy"]

    print("\n=== Accuracy by task type (cot_greedy_256 vs cot_majority_n=4) ===")
    for model in sorted(per_type["model"].unique()):
        print(f"\n  {model.split('/')[-1]}:")
        sub = per_type[per_type["model"] == model]
        task_types = sorted(sub["task_type"].unique())

        for tt in task_types:
            direct = sub[
                (sub["strategy"] == "direct_greedy") &
                (sub["setting_value"] == 1) &
                (sub["task_type"] == tt)
            ]
            cot256 = sub[
                (sub["strategy"] == "cot_greedy") &
                (sub["setting_value"] == 256) &
                (sub["task_type"] == tt)
            ]
            cotm4 = sub[
                (sub["strategy"] == "cot_sampling_majority") &
                (sub["setting_value"] == 4) &
                (sub["task_type"] == tt)
            ]

            d_acc  = f"{direct['accuracy'].iloc[0]:.2f}" if not direct.empty else "n/a"
            c_acc  = f"{cot256['accuracy'].iloc[0]:.2f}" if not cot256.empty else "n/a"
            cm_acc = f"{cotm4['accuracy'].iloc[0]:.2f}"  if not cotm4.empty  else "n/a"

            print(
                f"    {tt:<20}  "
                f"direct={d_acc}  "
                f"cot256={c_acc}  "
                f"majority_n4={cm_acc}"
            )


def run_analysis(dfs):
    enriched = _enrich(dfs["summary"])
    per_type = dfs.get("per_type", pd.DataFrame())

    print("\nPlot 1 — accuracy vs N")
    plot_accuracy_vs_n(enriched)

    print("Plot 2 — CoT depth")
    plot_cot_depth(enriched)

    print("Plot 3 — frontier: accuracy vs latency")
    plot_frontier_latency(enriched)

    print("Plot 4 — frontier: accuracy vs tokens")
    plot_frontier_tokens(enriched)

    print("Plot 5 — self-consistency vs single CoT")
    plot_self_consistency(enriched)

    print("Plot 6 — efficiency")
    plot_efficiency(enriched)

    if not per_type.empty:
        print("Plot 7 — per task type")
        plot_per_task_type(per_type)

    print("Plot 8 — depth vs diversity")
    plot_depth_vs_diversity(enriched)

    _print_summary(enriched, per_type)
