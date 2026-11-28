"""
plot_results.py — Generate comparison charts from eval_results.json
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

POLICIES = ["random", "no_op", "conservative", "reactive", "ppo", "grpo"]
DIFFICULTIES = ["easy", "medium", "hard"]
COLORS = {
    "random":       "#95a5a6",
    "no_op":        "#e74c3c",
    "conservative": "#f39c12",
    "reactive":     "#3498db",
    "ppo":          "#9b59b6",
    "grpo":         "#2ecc71",
}


def plot_comparison(eval_path: str, out_path: str):
    if not os.path.exists(eval_path):
        print(f"[ERROR] {eval_path} not found. Run eval_all_agents.py first.")
        return

    with open(eval_path) as f:
        data = json.load(f)

    x = np.arange(len(DIFFICULTIES))
    n_policies = len(POLICIES)
    total_width = 0.8
    bar_w = total_width / n_policies

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    for i, policy in enumerate(POLICIES):
        vals = []
        for diff in DIFFICULTIES:
            v = data.get(diff, {}).get(policy)
            vals.append(float(v) if v is not None else np.nan)
        offset = (i - n_policies / 2 + 0.5) * bar_w
        bars = ax.bar(x + offset, vals, bar_w * 0.92, label=policy,
                      color=COLORS[policy], alpha=0.90, zorder=3)
        # Value labels on bars
        for bar, val in zip(bars, vals):
            if np.isnan(val):
                continue
            ypos = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2,
                    ypos + (1.5 if ypos >= 0 else -3.5),
                    f"{val:.1f}",
                    ha="center", va="bottom" if ypos >= 0 else "top",
                    fontsize=7, color="white", fontweight="bold")

    ax.axhline(0, color="white", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in DIFFICULTIES],
                       fontsize=13, color="white")
    ax.set_ylabel("Average Episodic Reward", fontsize=12, color="white")
    ax.set_title("PPO → GRPO Two-Stage Pipeline vs Baselines\n"
                 "AI Governance & Rollout Orchestrator — Phase 5B",
                 fontsize=14, color="white", pad=15)
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, color="white")
    ax.set_axisbelow(True)

    legend = ax.legend(title="Policy", loc="upper right",
                       framealpha=0.3, facecolor="#0f3460",
                       labelcolor="white", title_fontsize=10)
    plt.setp(legend.get_title(), color="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[OK] Chart saved to: {out_path}")
    plt.close()


def plot_ppo_curve(stats_path: str, out_path: str):
    """Plot PPO training reward curve if available."""
    if not os.path.exists(stats_path):
        print(f"[SKIP] {stats_path} not found - no PPO curve to plot.")
        return

    with open(stats_path) as f:
        data = json.load(f)

    curve = data.get("reward_curve", [])
    if not curve:
        print("[SKIP] reward_curve is empty.")
        return

    timesteps = [pt[0] for pt in curve]
    rewards   = [pt[1] for pt in curve]

    # Smoothed
    window = max(1, len(rewards) // 10)
    smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    ax.plot(timesteps[:len(smoothed)], smoothed,
            color="#9b59b6", linewidth=2, label="PPO (smoothed)")
    ax.scatter(timesteps, rewards, color="#9b59b6",
               alpha=0.3, s=10, zorder=2)
    ax.axhline(0, color="white", linewidth=0.6, linestyle="--", alpha=0.4)

    ax.set_xlabel("Timesteps", fontsize=12, color="white")
    ax.set_ylabel("Episode Reward", fontsize=12, color="white")
    ax.set_title(f"PPO Training Reward Curve — difficulty={data.get('difficulty','?')}",
                 fontsize=13, color="white")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, color="white")
    ax.legend(labelcolor="white", facecolor="#0f3460", framealpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[OK] PPO curve saved to: {out_path}")
    plt.close()


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Main comparison chart
    plot_comparison(
        eval_path=os.path.join(RESULTS_DIR, "eval_results.json"),
        out_path =os.path.join(RESULTS_DIR, "baseline_vs_trained.png"),
    )

    # PPO curve (try each difficulty)
    for diff in DIFFICULTIES:
        stats_path = os.path.join(RESULTS_DIR, f"ppo_training_stats_{diff}.json")
        out_path   = os.path.join(RESULTS_DIR, f"ppo_reward_curve_{diff}.png")
        plot_ppo_curve(stats_path, out_path)
