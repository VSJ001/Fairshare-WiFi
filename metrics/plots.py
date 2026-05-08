import os
import numpy as np

_SCHED_COLORS = {
    "FIFOScheduler":     "#e74c3c",
    "PriorityScheduler": "#3498db",
    "WFQScheduler":      "#2ecc71",
    "DKernelUCB":        "#9b59b6",
    "D-KernelUCB":       "#9b59b6",
    "DKernelUCB-warm":   "#9b59b6",
    "DKernelUCB-cold":   "#c39bd3",
    "LinUCB":            "#e67e22",
    "DLinUCB":           "#1abc9c",
    "D-LinUCB":          "#1abc9c",
    "PlainUCB":          "#95a5a6",
}
_DEFAULT_COLOR = "#7f8c8d"


def _color(name):
    return _SCHED_COLORS.get(name, _SCHED_COLORS.get(_short(name), _DEFAULT_COLOR))


def _short(name):
    return name.replace("Scheduler", "")


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _plt():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError("matplotlib required: pip install matplotlib")


def plot_per_user_throughput(results: list, output_dir: str = "results/plots"):
    plt = _plt()
    _ensure_dir(output_dir)

    n_users = len(results[0]["per_user_throughput_bps"])
    n_scheds = len(results)
    x = np.arange(n_users)
    width = 0.8 / n_scheds

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, r in enumerate(results):
        tp_kbps = [b / 1000 for b in r["per_user_throughput_bps"]]
        offset = (i - (n_scheds - 1) / 2) * width
        ax.bar(x + offset, tp_kbps, width,
               label=_short(r["scheduler"]), color=_color(r["scheduler"]),
               alpha=0.85, edgecolor="white")

    ax.set_xlabel("User ID")
    ax.set_ylabel("Throughput (kbps)")
    ax.set_title("Per-User Throughput by Scheduler — Experiment 1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"User {i}" for i in range(n_users)])
    ax.legend()
    ax.grid(axis="y", alpha=0.4)

    path = os.path.join(output_dir, "exp1_per_user_throughput.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_aggregate_comparison(results: list, output_dir: str = "results/plots"):
    plt = _plt()
    _ensure_dir(output_dir)

    metrics = ["jains_fairness_index", "normalized_throughput", "composite_reward"]
    labels  = ["JFI", "Norm. Throughput", "Composite Reward"]
    names   = [_short(r["scheduler"]) for r in results]
    x = np.arange(len(metrics))
    width = 0.8 / len(results)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, r in enumerate(results):
        vals = [r[m] for m in metrics]
        offset = (i - (len(results) - 1) / 2) * width
        ax.bar(x + offset, vals, width,
               label=names[i], color=_color(r["scheduler"]),
               alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Aggregate Metrics by Scheduler — Experiment 1")
    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    path = os.path.join(output_dir, "exp1_aggregate_comparison.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_jfi_trajectory(
    loggers: dict,
    events: list = None,
    output_dir: str = "results/plots",
    title: str = "JFI Over Time",
    filename: str = "jfi_trajectory.png",
):
    plt = _plt()
    _ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(11, 5))

    for name, logger in loggers.items():
        ax.plot(logger.times(), logger.jfi_series(),
                label=_short(name), color=_color(name), linewidth=1.8)

    if events:
        for t, label in events:
            ax.axvline(x=t, color="black", linestyle="--", linewidth=1, alpha=0.7)
            ax.text(t + 0.5, 0.05, label, fontsize=8, color="black", alpha=0.9)

    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Jain's Fairness Index")
    ax.set_title(title)
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.35)

    path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_throughput_trajectory(
    loggers: dict,
    events: list = None,
    output_dir: str = "results/plots",
    title: str = "Normalised Throughput Over Time",
    filename: str = "throughput_trajectory.png",
):
    plt = _plt()
    _ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(11, 5))

    for name, logger in loggers.items():
        ax.plot(logger.times(), logger.throughput_series(),
                label=_short(name), color=_color(name), linewidth=1.8)

    if events:
        for t, label in events:
            ax.axvline(x=t, color="black", linestyle="--", linewidth=1, alpha=0.7)
            ax.text(t + 0.5, 0.02, label, fontsize=8, alpha=0.9)

    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Normalised Throughput")
    ax.set_title(title)
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(alpha=0.35)

    path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_active_users(
    logger,
    events: list = None,
    output_dir: str = "results/plots",
    filename: str = "active_users.png",
):
    plt = _plt()
    _ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.step(logger.times(), logger.active_users_series(),
            where="post", color="#2c3e50", linewidth=1.8)

    if events:
        for t, label in events:
            ax.axvline(x=t, color="red", linestyle="--", linewidth=1, alpha=0.7)
            ax.text(t + 0.5, 0.2, label, fontsize=8, color="red")

    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Active Users")
    ax.set_title("Active User Count Over Time")
    ax.set_ylim(0)
    ax.grid(alpha=0.35)

    path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_pareto_frontier(
    sweep_results: list,
    output_dir: str = "results/plots",
):
    plt = _plt()
    _ensure_dir(output_dir)

    by_sched = {}
    for r in sweep_results:
        by_sched.setdefault(r["scheduler"], []).append(r)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, records in by_sched.items():
        records_sorted = sorted(records, key=lambda r: r["fairness_weight"])
        xs = [r["normalized_throughput"] for r in records_sorted]
        ys = [r["jfi"] for r in records_sorted]
        ws = [r["fairness_weight"] for r in records_sorted]

        ax.scatter(xs, ys, label=_short(name), color=_color(name), s=55, alpha=0.85)
        ax.plot(xs, ys, color=_color(name), linewidth=0.9, alpha=0.5)

        for x_pt, y_pt, w in zip(xs, ys, ws):
            if abs(w - 0.7) < 0.01:
                ax.annotate("w=0.7", (x_pt, y_pt),
                            textcoords="offset points", xytext=(4, 4),
                            fontsize=7, color=_color(name))

    ax.set_xlabel("Normalised Throughput")
    ax.set_ylabel("Jain's Fairness Index")
    ax.set_title("Fairness–Efficiency Pareto Frontier — Experiment 5")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.35)

    path = os.path.join(output_dir, "exp5_pareto_frontier.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_reward_weight_sweep(
    sweep_results: list,
    output_dir: str = "results/plots",
):
    plt = _plt()
    _ensure_dir(output_dir)

    by_sched = {}
    for r in sweep_results:
        by_sched.setdefault(r["scheduler"], []).append(r)

    fig, ax = plt.subplots(figsize=(9, 5))

    for name, records in by_sched.items():
        records_sorted = sorted(records, key=lambda r: r["fairness_weight"])
        ws = [r["fairness_weight"] for r in records_sorted]
        rewards = [r["composite_reward"] for r in records_sorted]
        ax.plot(ws, rewards, label=_short(name),
                color=_color(name), linewidth=1.8, marker="o", markersize=4)

    ax.axvline(x=0.7, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(0.71, 0.02, "default (0.7)", fontsize=8, alpha=0.8)
    ax.set_xlabel("Fairness Weight (w)")
    ax.set_ylabel("Composite Reward")
    ax.set_title("Composite Reward vs Fairness Weight — Experiment 5")
    ax.legend()
    ax.grid(alpha=0.35)

    path = os.path.join(output_dir, "exp5_reward_sweep.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")
