from pathlib import Path
import json

import gradio as gr

from ai_governance_env.analyzer import analyze_jsonl_lines


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
STEP_LOGS_DIR = RESULTS_DIR / "step_logs"


def _safe_read_json(path: Path):
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _eval_results_table():
    """Build headers + rows for Compare Agents table from eval_results.json."""
    data = _safe_read_json(RESULTS_DIR / "eval_results.json")
    if not data:
        return ["Agent", "Easy", "Medium", "Hard"], []

    difficulties = ["easy", "medium", "hard"]
    agents = ["random", "no_op", "conservative", "reactive", "ppo", "grpo"]
    headers = ["Agent"] + [d.capitalize() for d in difficulties]
    rows = []
    for agent in agents:
        row = [agent]
        for d in difficulties:
            v = data.get(d, {}).get(agent)
            if v is None:
                row.append(None)
            else:
                row.append(round(float(v), 4))
        rows.append(row)
    return headers, rows


def _list_step_logs():
    if not STEP_LOGS_DIR.exists():
        return []
    return sorted([p.name for p in STEP_LOGS_DIR.glob("*.jsonl")])


def preview_step_log(filename: str, max_lines: int):
    if not filename:
        return "Choose a log file."
    path = STEP_LOGS_DIR / filename
    if not path.exists():
        return f"File not found: {path}"
    rows = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                rows.append(line.rstrip("\n"))
    except Exception as exc:
        return f"Failed reading file: {exc}"
    if not rows:
        return "(empty log)"
    return "\n".join(rows)


def analyze_step_log_summary(filename: str):
    if not filename:
        return {}
    path = STEP_LOGS_DIR / filename
    if not path.exists():
        return {"error": f"File not found: {path}"}
    try:
        with path.open("r", encoding="utf-8") as f:
            report = analyze_jsonl_lines(f.read().splitlines(), filename=filename)
        return {
            "summary": report["summary"],
            "safety_flags": report["safety_flags"],
            "reward_pillars": report["reward_pillars"],
        }
    except Exception as exc:
        return {"error": str(exc)}


def refresh_logs():
    logs = _list_step_logs()
    return gr.update(choices=logs, value=(logs[0] if logs else None))


_headers, _rows = _eval_results_table()

with gr.Blocks(title="Stratum - AI Governance & Rollout Orchestrator") as demo:
    gr.Markdown(
        """
        # Stratum: AI Governance & Rollout Orchestrator
        Train and evaluate governance policies under safety, fairness, and utility trade-offs.

        Use **Compare Agents** for evaluation charts and tables, and **Training Insights** for PPO curves and step logs.
        """
    )

    with gr.Tabs():
        with gr.Tab("Compare Agents"):
            baseline_img = gr.Image(
                value=str(RESULTS_DIR / "baseline_vs_trained.png"),
                label="Baseline vs Trained",
                interactive=False,
            )
            gr.Markdown("### Mean episodic reward (from `results/eval_results.json`)")
            eval_table = gr.Dataframe(
                value=_rows,
                headers=_headers,
                datatype=["str", "number", "number", "number"],
                label="Evaluation summary",
                interactive=False,
                wrap=True,
            )

        with gr.Tab("Training Insights"):
            with gr.Row():
                easy_img = gr.Image(value=str(RESULTS_DIR / "ppo_reward_curve_easy.png"), label="PPO Easy", interactive=False)
                med_img = gr.Image(value=str(RESULTS_DIR / "ppo_reward_curve_medium.png"), label="PPO Medium", interactive=False)
                hard_img = gr.Image(value=str(RESULTS_DIR / "ppo_reward_curve_hard.png"), label="PPO Hard", interactive=False)

            gr.Markdown("## Canonical Step Logs")
            with gr.Row():
                log_dropdown = gr.Dropdown(choices=_list_step_logs(), label="Step Log File")
                max_lines = gr.Slider(minimum=5, maximum=200, value=30, step=5, label="Preview Lines")
                refresh_btn = gr.Button("Refresh Log List")
            log_preview = gr.Code(label="Log Preview", language="json")
            log_audit = gr.JSON(label="Stratum Trajectory Audit Summary")

            log_dropdown.change(preview_step_log, inputs=[log_dropdown, max_lines], outputs=log_preview)
            log_dropdown.change(analyze_step_log_summary, inputs=[log_dropdown], outputs=log_audit)
            max_lines.change(preview_step_log, inputs=[log_dropdown, max_lines], outputs=log_preview)
            refresh_btn.click(refresh_logs, outputs=log_dropdown)

        with gr.Tab("About"):
            gr.Markdown(
                """
                ### Why this environment?
                Stratum models real governance decisions during AI rollout: ramping canary traffic,
                tightening filters, rollback triggers, and policy compliance under uncertainty.

                ### Suggested reviewer flow
                1. Compare trained vs baseline outcomes in **Compare Agents** (chart + table).
                2. Inspect reward curves and step logs in **Training Insights**.
                """
            )


if __name__ == "__main__":
    demo.launch()
