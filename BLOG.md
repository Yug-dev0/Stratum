<div align="center">

# 🚀 Building Stratum
### Our Journey into Governance RL at the OpenEnv Hackathon

</div>

<br>

### 📖 Introduction

Built by **Yug Patel** (`Yug-dev0`), **Stratum** is an AI operations governance environment where an agent must balance safety, fairness, cost, and business impact over time rather than optimizing a single game-style score.

This is the story of how **Stratum** came together.

---

## 📌 The Core Problem & Our Approach

### ⚠️ The Problem

As companies adopt dozens of AI models across products (search, recommendations, agents, internal tools), they face a new class of operational risk: **silent failures in AI behavior**. 

> Unlike traditional software bugs that crash loudly, AI failures often happen quietly. They harm users, violate policy, or slowly degrade business metrics without triggering immediate alarms.

At enterprise scale, this creates a massive governance bottleneck:

| ❌ The Pain Point | 📉 The Impact |
|:---|:---|
| **Tracking is impossible** | Humans cannot manually track which model versions are live across hundreds of microservices. |
| **Monitoring is fragmented** | A model might have great latency, but subtly drift in fairness or occasionally output high-severity policy violations. |
| **Trade-offs are ignored** | Fixing a safety issue often means cranking up filters, plummeting the usefulness (and revenue) of the app. |

Currently, teams rely on slow manual reviews or brittle hard-coded rules. There is no automated, intelligent system that can observe the full context—safety, fairness, and utility—and coordinate safe rollouts, shadow deployments, or emergency rollbacks across an entire AI portfolio.

---

### 🎮 Why we did not build a game

Many hackathon environments are game-like by design: easy to start, easy to score, and easy to visualize. But we wanted to model the decisions that teams *actually* face when deploying LLMs:
- ⚖️ How much risk is acceptable?
- 🛡️ When should a safer model be used?
- 👁️ When should traffic be escalated to human review?

These are sequential, trade-off-heavy decisions, making them a strong fit for Reinforcement Learning (RL).

---

### 🌍 What Stratum simulates

As organizations deploy many AI models, they face operational risk: **silent failures in model behavior**. Teams struggle to track model versions, monitor behavior, and coordinate safe rollouts. 

Stratum frames this as a **sequential decision-making problem**. The agent observes governance signals like:
- 🚨 **Safety incidents** & ⚖️ **Fairness drift**
- 📋 **Compliance state** & 📈 **Business metrics**

[🔗 Read OpenEnv Documentation](https://github.com/meta-pytorch/OpenEnv)

---

## 🤝 Architecture & Ownership

The system was built end-to-end with modular separation across layers:
- 🧠 **Environment & Guardrails**: OpenEnv core dynamics, 5-pillar reward engine, structured logging, and plotting tools.
- 🚀 **Training & Web Platform**: PPO/GRPO pipeline, FastAPI command landing page, interactive Operator Sandbox, and custom `.jsonl` log analyzer.

Everything connects into one shared goal: *ship something people can actually run, inspect, and build on.*

---

## 🧗 Biggest Challenges & What We Learned

### 1️⃣ Learning RL while building
To avoid overthinking, we followed a strict build order: get minimal `reset`/`step` working, make transitions coherent, and only then add training complexity.

### 2️⃣ Reward design for governance is hard
We gradually built a **multi-signal reward structure** with meaningful penalties and trade-offs, then used logging to verify behavior instead of trusting single aggregate scores.

### 3️⃣ GRPO confusion and pipeline redesign
We started with GRPO because it matches LLM-style fine-tuning. After deep debugging, we rebuilt the training loop with **PPO-style policy improvement intuition** while retaining GRPO's group-relative mechanism.

### 4️⃣ CPU-only constraints
Most work happened on a small laptop CPU. Hard-mode long runs were not feasible, so we adapted with short smoke runs locally, heavy focus on structured logs, and deployment-ready packaging.

---

## 📊 Training Performance & Visuals

Here is a look at our PPO reward curves across different difficulty settings:

<p align="center">
  <img src="results/ppo_reward_curve_easy.png" width="32%" title="Easy Mode" />
  <img src="results/ppo_reward_curve_medium.png" width="32%" title="Medium Mode" />
  <img src="results/ppo_reward_curve_hard.png" width="32%" title="Hard Mode" />
</p>

### 🏆 Final Evaluation

When compared against handcrafted baselines and GRPO, our PPO agent showed significant improvements, particularly on the easy and medium settings. The environment successfully penalizes poor safety and compliance choices, ensuring that the agents must learn a balanced rollout strategy.

<p align="center">
  <img src="results/baseline_vs_trained.png" width="80%" title="Baseline vs Trained" />
  <br><i>Mean reward comparison across handcrafted baselines, PPO, and GRPO policies.</i>
</p>

---

<div align="center">

## 🚀 Call to Action: Try Stratum

Want to see Stratum in action? You can interact with our live environment or dig into our repository!
<br>

[![GitHub Repository](https://img.shields.io/badge/🎯_View_on_GitHub-Repository-blue?style=for-the-badge&padding=large)](https://github.com/Yug-dev0/Stratum)
&nbsp;&nbsp;
[![Explore the Notebook](https://img.shields.io/badge/📓_Explore_the_Notebook-Training_Logs-orange?style=for-the-badge&padding=large)](https://github.com/Yug-dev0/Stratum/blob/main/training_run_notebook.ipynb)

</div>

---

## 🌟 Conclusion: Why This Matters to Us

We approached this hackathon as a product sprint: environment, training, evidence, reproducibility, and UI - all connected.

By the end, Stratum became more than an environment file. It features PPO + GRPO training pipelines, `BalancedPolicy` & `AdaptivePolicy` baselines, reusable `.jsonl` trajectory analysis (`ai_governance_env.analyzer`) with A–F health grading, a calm FastAPI command platform (`/`) with an interactive **Operator Sandbox** (`/sandbox`), and structured CSV/JSONL exports. Most importantly, we can now inspect *why* an agent behaved a certain way, not just whether a final score went up or down.

Stratum is not "finished," but it is a strong foundation. With better compute, we can scale harder scenarios. For us, that is the real win: **we did not just submit an idea - we shipped a system that others can run, audit, and improve.**

<div align="center">
<br>
<i>Built by Yug Patel (Yug-dev0)</i> 🚀
</div>
