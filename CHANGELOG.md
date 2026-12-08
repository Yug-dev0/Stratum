# Changelog

All notable upgrades made to **Stratum** by **Yug Patel** (`Yug-dev0`).

## v1.1.0 — Adaptive Governance, Reusable Analyzer, Copilot Advisor & Multi-Seed Suite

### Core Environment & Analytics (`ai_governance_env/`)
- Added `AdaptivePolicy`, `POLICY_REGISTRY`, and `make_policy()` in `policy_engine.py`, wired across `GovernanceEnv`, `cli.py`, `eval_baselines.py`, and `server.py`.
- Extracted reusable `.jsonl` trajectory analyzer (`ai_governance_env/analyzer.py`) with A–F operational health grading (`compute_trajectory_health_grade`), log comparison, and CSV export (`export_report_csv`).
- Added `GovernanceObservation.risk_score()` & `to_compact_dict()` (`schemas.py`), `RewardBreakdown.as_dict()` & `dominant_pillar()` (`reward_engine.py`), and `ScenarioConfig.summary()` & `get_scenario()` (`scenarios.py`).
- Added human-audit fairness drift mitigation and shadow capacity consumption in `transition_engine.py`.
- Added `GovernanceEnv.close()`, context manager support, `replay_actions()`, `--export-jsonl` CLI export, `parse_action_with_diagnostics()` + optional few-shot prompting (`prompting.py`), `ValidationResult.to_dict()` (`validators.py`), `read_jsonl()` (`logging_utils.py`), and normalized Gym `review_level` + `episode_summary` (`gym_wrapper.py`).
- Added Stratum JSONL Trajectory Audit Summary to Gradio `app.py` and rewrote `ai_governance_env/README.md`.

### FastAPI Backend & Web UI (`server.py`, `web/`)
- Added `POST /api/session/batch_compare`, `DELETE /api/session/{id}`, `GET /api/session/{id}/export/csv`, `GET /api/session/{id}/recommendation`, `POST /api/logs/analyze/csv`, `GET /api/logs/leaderboard`, `5 MB` upload size guard, and `X-Process-Time-Ms` latency middleware.
- Added **AI Advise** copilot, **Adaptive ×10**, **3-Seed Avg**, **Leaderboard**, **Export .csv** / **Export Audit CSV**, **Risk Gauge & Dominant Pillar**, and auto-play **Step Speed selector + Spacebar** shortcut in `/sandbox`.
- Added live `GET /api/meta` benchmark badge and `:focus-visible` keyboard navigation in `web/index.html`.
- Expanded `pytest` suite from `53` to `65` tests and bumped project version to `1.1.0`.

## v1.0.0 — Full Platform & Simulation Hardening

### Core Environment & RL Stack (`ai_governance_env/`)
- Fixed `reset()` breakdown state clearing and validation error state synchronization in `GovernanceEnv`.
- Implemented real `ShadowModelSlot` clearing/population, `DeploymentSnapshot` rollback snapshotting, safety filter latency & incident mitigation, review capacity deduction, and `RegulatoryMode.STRICT` triggers/decay in `transition_engine.py`.
- Populated authentic telemetry (`avg_latency_ms`, `fairness.drift_score_avg`, `shadow_models`, `compliance_ok`, `review_capacity_remaining`, `high_severity_incidents`) inside `GovernanceEnv._build_observation()`.
- Added `OBS_FEATURE_NAMES` (30 named features) and `explain_observation()` in `gym_wrapper.py`.
- Added `BalancedPolicy` heuristic alongside `NoOpPolicy`, `ConservativePolicy`, and `ReactiveHeuristicPolicy`.
- Enforced `math.isfinite` bounds checks and explicit error grounding hints in `validators.py`.
- Added `GovernanceObservation.summary()` helper in `schemas.py`.
- Added standalone CLI harness (`python -m ai_governance_env.cli` / `stratum-cli`) and extended `eval_baselines.py` with `balanced`, `--episodes`, `--seed`, and `--json`.

### FastAPI Backend & REST API (`server.py`)
- Added `GET /api/meta`, `GET /api/scenarios`, `GET /api/session/{session_id}`, `GET /api/session/{session_id}/obs_vector`, `GET /api/session/{session_id}/export`, `POST /api/session/compare`, and `POST /api/logs/compare`.
- Added session TTL expiration cleanup (`SESSION_TTL_SECONDS = 3600`), active session count in `/api/health`, numeric `custom_decision` validation guards, `shadow_fraction` telemetry, OpenAPI tags, and `--host`/`--port` CLI flags.

### Operator Sandbox & Landing UI (`web/`)
- **Operator Sandbox (`/sandbox`):** Added `Export .jsonl`, `Audit Episode`, `Shadow Fraction` slider, `Balanced ×10`, `▶ Play Episode / Pause` stepper, live Head-to-Head Policy Comparison table, toggleable `30-DIM OBS` vector inspector drawer, side-by-side `Diff Logs` viewer, flag filter pills + search in the Custom JSONL Analyzer, live latency & shadow capacity telemetry, and `R` reset shortcut.
- **Landing Page (`/`):** Dynamically hydrated tier curriculum cards from `GET /api/scenarios`, footer system health from `GET /api/health`, `aria-label` attributes, and `@media (prefers-reduced-motion: reduce)` styles.

### Testing, Packaging & CI
- Built a comprehensive `pytest` suite covering rewards, transitions, Gym wrapper, schemas, validators, policies, prompting, scenarios, logging utilities, CLI, JSONL analyzer, and FastAPI endpoints (`53` tests).
- Added `Makefile`, `pyproject.toml`, and GitHub Actions CI (`.github/workflows/ci.yml`) testing Python `3.11` and `3.13`.
