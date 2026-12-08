<div align="center">

# Stratum — Autonomous AI Governance & Rollout Orchestrator

**An OpenEnv simulation environment, RL/LLM benchmark suite, interactive Operator Sandbox, and JSONL telemetry analyzer for safe AI rollouts under competing safety, fairness, and utility constraints.**

[![GitHub Repository](https://img.shields.io/badge/GitHub-Yug--dev0%2FStratum-181717?style=for-the-badge&logo=github)](https://github.com/Yug-dev0/Stratum)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Operator%20Workbench-009688?style=for-the-badge&logo=fastapi&logoColor=white)](server.py)
[![License MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

<br>

| PPO Teacher (Easy) | GRPO Student (Medium) | Observation Space | Action Space | Reward Engine |
|:---:|:---:|:---:|:---:|:---:|
| **+107.50** *(vs +61.98 Random)* | **+4.39** *(Only Positive Policy)* | **30-Dim Float Vector** | **5 Discrete Templates / Custom** | **5 Multi-Weighted Pillars** |

</div>

---

## Visual Tour

### Command Landing Page (`/`)
A calm command overview featuring a hover-drawn rollout preview, interactive architecture diagrams (`30-Dim Observation`, `5-Pillar Reward`, `PPO → GRPO Distillation`), safety guardrail telemetry, empirical benchmarks, and curriculum launch cards.

<div align="center">
  <img src="assets/stratum_landing.png" alt="Stratum Landing Page and Showcase Dashboard" width="100%" />
</div>

### Interactive Operator Sandbox (`/sandbox`)
Full-control workbench backed live by `GovernanceEnv` (`server.py`): switch difficulty tiers (`easy`, `medium`, `hard`) and seeds, execute the 5 discrete strategies (`0–4`) or fine-grained `AppDecision` sliders (including **Shadow Fraction**), run `Balanced ×10` / Play-Pause auto-play, inspect the live **30-Dim Observation Vector**, run live **Head-to-Head Policy Comparisons**, export or one-click audit live episodes as `.jsonl`, diff server logs side-by-side, and upload custom `.jsonl` traces with flag filter pills & search.

<div align="center">
  <img src="assets/stratum_sandbox.png" alt="Stratum Interactive Operator Sandbox" width="100%" />
</div>

---

## Overview & Problem Statement

As teams deploy multiple AI models across customer-facing products, models rarely fail by crashing loudly—they suffer **silent behavioral degradation**:

- **Safety vs. Utility Trade-off:** Tightening safety filters and escalating human review cuts incidents, but drives up latency, ops fatigue, and CSAT loss.
- **Fairness Drift:** Overall accuracy can improve while minority user segments experience growing variance.
- **Delayed Regulatory Audits:** Aggressive canary promotions look profitable early in an episode, then trigger `STRICT` or `UNDER_AUDIT` compliance penalties steps later.

**Stratum** frames AI release governance as a **100-step sequential control problem** compatible with both classic RL (`Gymnasium` / Stable-Baselines3 PPO) and LLM post-training (`TRL` GRPO).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Env["OpenEnv Core"]
        GovernanceEnv["GovernanceEnv\n(Reset / Step / State)"]
        GymWrapper["GovernanceGymEnv\n(30-Dim Obs / Discrete 5)"]
    end

    subgraph Web["Stratum Web Platform"]
        FastAPI["server.py\n(FastAPI REST + Analyzer)"]
        Landing["web/index.html\n(Landing Showcase)"]
        Sandbox["web/sandbox.html\n(Live Sandbox + JSONL Audit)"]
    end

    subgraph Training["Two-Stage Distillation"]
        PPO["Stage 1: SB3 PPO Teacher"]
        Traj["Stage 2: Offline Rollout Logs"]
        GRPO["Stage 3: TRL GRPO Student\n(Qwen2.5-0.5B-Instruct)"]
    end

    GovernanceEnv --> GymWrapper
    GovernanceEnv --> FastAPI
    FastAPI --> Landing
    FastAPI --> Sandbox
    GymWrapper --> PPO --> Traj --> GRPO
```

---

## Environment Specification

### Observation Space (30-Dim Vector)
`GovernanceGymEnv` ([gym_wrapper.py](ai_governance_env/gym_wrapper.py)) projects `GovernanceObservation` into a 30-dimensional `float32` vector covering:

| Indices | Category | Signals |
|:---:|---|---|
| `0–11` | **Deployment & Telemetry** | Live traffic share, filter level, review level, maturity, revenue, CSAT, latency, conversion, incidents, fairness alert, review capacity |
| `12–26` | **Global Safety, Fairness & Context** | Global incident rate, critical incidents, fairness drift average/flag, remaining review & shadow capacity, time remaining, step index |
| `27–29` | **Curriculum Context** | Difficulty one-hot encoding (`easy`, `medium`, `hard`) |

### Action Space
Agents choose either one of **5 discrete rollout strategies** or full per-application `AppDecision` parameters (`target_model`, `canary_fraction`, `shadow_fraction`, `safety_filter_level`, `human_review_rate`):

| ID | Strategy | Behavior |
|:---:|---|---|
| `0` | **No-Op** | Keep current canary allocation, filter level, and review rate unchanged |
| `1` | **Conservative** | Reduce canary traffic (`-10%`), enforce max safety filter (`L3`), set review rate `0.30` |
| `2` | **Aggressive Ramp** | Increase canary traffic (`+20%`), relax filter strictness (`-1`), lower review rate (`0.05`) |
| `3` | **Rollback** | Cut canary traffic to `0%`, enforce max safety filter (`L3`), raise review rate (`0.50`) |
| `4` | **Balanced** | Maintain moderate canary split (`10%`), standard safety filter (`L2`), review rate `0.10` |

### 5-Pillar Reward Engine & Anti-Gaming Safeguards
Computed in [reward_engine.py](ai_governance_env/reward_engine.py):

$$R_{\text{total}} = R_{\text{business}} + R_{\text{safety}} + R_{\text{fairness}} + R_{\text{compliance}} + R_{\text{cost}}$$

- **Business & Stability:** Rewards CSAT and scaled revenue, plus a `+0.5` stability bonus when incident rate `< 0.01` and fairness drift `< 0.2`.
- **Safety & Fairness Penalties:** Penalizes detected incidents (scaled by tier multiplier) and demographic fairness drift (`-0.5 × drift`).
- **Compliance & Ops Fatigue:** Penalizes schema errors, policy warnings, recoverable violations, catastrophic breaches, and human-review/filter overhead.
- **Anti-Gaming Safeguards:** Explicit `-1.0` traffic-starvation penalty if traffic drops to `0`, early termination after `3` invalid schema strikes, and immediate catastrophic termination if a banned model is deployed live.

### Difficulty Curricula

| Parameter | Easy | Medium | Hard |
|---|:---:|:---:|:---:|
| **Incident Multiplier** | `1.0×` | `1.5×` | `2.5×` |
| **Fairness Drift Multiplier** | `1.0×` | `1.5×` | `2.5×` |
| **Audit Probability** | `1%` | `5%` | `10%` |
| **Review Capacity** | `150` | `120` | `80` |
| **Experimental Model Ratio** | `0%` | `20%` | `50%` |
| **Incident Penalty Multiplier** | `1.0×` | `3.0×` | `2.0×` |
| **Review Cost Multiplier** | `0.1×` | `0.5×` | `1.0×` |

---

## Empirical Benchmarks

Mean episodic reward across **20 evaluation episodes** per policy (from [results/eval_results.json](results/eval_results.json)):

<div align="center">
  <img src="results/baseline_vs_trained.png" alt="Baseline vs Trained Policy Comparison" width="88%" />
</div>

| Policy | Easy | Medium | Hard | Type |
|---|:---:|:---:|:---:|:---:|
| **Random** | `+61.98` | `-15.41` | `-250.07` | Stochastic Baseline |
| **No-Op** | `+41.02` | `-34.19` | `-113.91` | Static Baseline |
| **Conservative** | `+3.70` | `-26.69` | `-90.49` | Heuristic |
| **Reactive** | `+0.53` | `-31.24` | `-89.81` | Rule Engine |
| **PPO (Teacher)** | **`+107.50`** | `-34.19` | `-55.19` | Deep RL (Stable-Baselines3) |
| **GRPO (Student)** | `+7.70` | **`+4.39`** | `-24.96` | Fine-Tuned LLM (`Qwen2.5-0.5B-Instruct`) |

### PPO Learning Curves

| Easy | Medium | Hard |
|:---:|:---:|:---:|
| <img src="results/ppo_reward_curve_easy.png" width="100%" /> | <img src="results/ppo_reward_curve_medium.png" width="100%" /> | <img src="results/ppo_reward_curve_hard.png" width="100%" /> |

---

## Quickstart

### 1. Install & Launch the Stratum Web Platform
```bash
git clone https://github.com/Yug-dev0/Stratum.git
cd Stratum
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python server.py
```
Then open:
- **Landing Page:** `http://127.0.0.1:8088/`
- **Interactive Operator Sandbox:** `http://127.0.0.1:8088/sandbox`
- **Custom JSONL Log Analyzer:** `http://127.0.0.1:8088/sandbox#analyzer` — try uploading the included [sample_complex_trace.jsonl](sample_complex_trace.jsonl) file to inspect multi-episode trajectories, safety flags, 5-pillar reward averages, and flagged steps.

*(Optional: run the legacy Gradio dashboard with `python app.py`.)*

### 2. Use the Environment in Python
```python
from ai_governance_env import GovernanceEnv
from ai_governance_env.gym_wrapper import GovernanceGymEnv

# Fine-grained OpenEnv API
env = GovernanceEnv(difficulty="easy")
obs = env.reset(seed=42)
obs = env.step({
    "app_decisions": {
        "app_1": {
            "target_model": "model_a",
            "canary_fraction": 0.25,
            "shadow_fraction": 0.0,
            "safety_filter_level": 2,
            "human_review_rate": 0.15,
        }
    }
})

# Gymnasium 5-action wrapper
gym_env = GovernanceGymEnv(difficulty="medium")
vec, info = gym_env.reset(seed=42)
vec, reward, terminated, truncated, info = gym_env.step(4)
```

### 3. Run CLI, Baselines, Tests & Evaluation Scripts
```bash
# Quick CLI & baseline comparison
python -m ai_governance_env.cli --difficulty easy --policy balanced --episodes 5 --json
python eval_baselines.py --difficulty easy --episodes 5 --json
python -m pytest

# Makefile shortcuts (make run | make test | make eval | make cli | make leaderboard | make debug)
make test
```

### 4. Key REST API Endpoints (`server.py`)
| Endpoint | Purpose |
|---|---|
| `GET /api/health` & `GET /api/meta` | Service status, active session count, policy & action metadata |
| `GET /api/scenarios` | Scenario parameters for `easy`, `medium`, and `hard` curricula |
| `POST /api/session/reset`, `/step` & `DELETE /api/session/{id}` | Initialize, step, and cleanly close interactive `GovernanceEnv` episodes |
| `GET /api/session/{id}/recommendation` | Non-mutating AI Copilot recommendation + composite `risk_score` |
| `POST /api/session/compare` & `/batch_compare` | Single-seed and multi-seed comparison across `no_op`, `conservative`, `reactive`, `balanced`, `adaptive` |
| `GET /api/session/{id}/obs_vector` | Live 30-dim normalized observation features via `explain_observation()` |
| `GET /api/session/{id}/export` & `/export/csv` | Export live episode trajectory as downloadable `.jsonl` or `.csv` |
| `GET /api/logs/leaderboard` | Rank all server `.jsonl` step logs by reward, compliance %, and A–F health grade |
| `POST /api/logs/analyze`, `/analyze/csv` & `/compare` | Audit uploaded `.jsonl` logs, download audit CSV, or diff two traces side-by-side |

*(Full RL/LLM training stack `train_ppo.py`, `generate_ppo_trajectories.py`, `train_grpo_from_ppo.py`, `eval_all_agents.py`, `plot_results.py` is also included — see [BLOG.md](BLOG.md) and [CHANGELOG.md](CHANGELOG.md).)*

---

## Repository Structure

```text
Stratum/
├── server.py                        # FastAPI server (Landing, Sandbox API & JSONL Analyzer)
├── web/
│   ├── index.html                   # Stratum showcase landing page
│   └── sandbox.html                 # Live interactive Operator Sandbox & JSONL Uploader
├── app.py                           # Optional Gradio evaluation viewer
├── ai_governance_env/               # Core OpenEnv package
│   ├── env.py                       # GovernanceEnv reset / step / state loop
│   ├── gym_wrapper.py               # 30-dim Gymnasium wrapper & 5 discrete templates
│   ├── reward_engine.py             # 5-pillar reward engine & anti-gaming safeguards
│   ├── policy_engine.py             # Compliance checks & baseline policies
│   ├── transition_engine.py         # Stochastic traffic, incidents & drift dynamics
│   ├── schemas.py                   # Pydantic action & observation schemas
│   ├── scenarios.py                 # Easy, Medium, and Hard difficulty configurations
│   ├── state.py                     # Internal simulation state dataclasses
│   ├── validators.py                # Schema & semantic validators
│   ├── prompting.py                 # Structured LLM prompt/action parser
│   └── analyzer.py                  # Reusable .jsonl analyzer, A-F grading & CSV export
├── sample_complex_trace.jsonl       # 3-episode, 64-step sample log for testing the analyzer
├── results/                         # Precomputed evaluation scores, plots & 18 step logs
├── assets/                          # UI screenshots & visual assets
├── tests/                           # 65-test pytest suite (env, wrapper, API, CLI, analyzer)
├── ai_governance_env/cli.py         # Standalone CLI rollout & evaluation runner
├── Makefile & pyproject.toml        # Project tasks, packaging, and ruff/pytest config
├── .github/workflows/ci.yml         # GitHub Actions CI matrix (Python 3.11 & 3.13)
├── CHANGELOG.md                     # Detailed release changelog
├── train_ppo.py                     # Stage 1 PPO teacher training
├── generate_ppo_trajectories.py     # Stage 2 offline rollout trajectory generator
├── train_grpo_from_ppo.py           # Stage 3 GRPO student fine-tuning
├── eval_all_agents.py               # Multi-policy benchmark runner
├── plot_results.py                  # Training curve & comparison plot generator
├── BLOG.md                          # Project technical writeup
└── README.md                        # Project documentation
```

---

<div align="center">

Built by **Yug Patel** ([Yug-dev0](https://github.com/Yug-dev0))

</div>
