# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
FastAPI application for the Cyber Incident Response Environment.
Unified FastAPI + Gradio entry point with production-grade aesthetics.
"""

import os
import sys
import json
import queue
import threading
from pathlib import Path
from typing import Generator, Optional, List

# ── sys.path bootstrap ─────────────────────────────────────────────────────────
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ── Global Environment Variables ─────────────────────────────────────────────
MODEL_NAME: str = os.environ.get("MODEL_NAME", "gpt-4o-mini")
API_BASE_URL: str = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
HF_TOKEN: str = os.environ.get("HF_TOKEN", "")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# ── FastAPI / OpenEnv Backend ──────────────────────────────────────────────────
try:
    from openenv.core.env_server.http_server import create_app
except ImportError as exc:
    raise ImportError("openenv-core is required. Install with: pip install openenv-core") from exc

from fastapi import FastAPI
from models import CIRAction, CIRObservationExtended
from server.environment import MyEnvironment, CyberIncidentResponseEnvironment

# Initialize the OpenEnv backend app
app: FastAPI = create_app(
    MyEnvironment,
    CIRAction,
    CIRObservationExtended,
    env_name="cyber_incident_response",
    max_concurrent_envs=4,
)

# ── Gradio Logic ───────────────────────────────────────────────────────────────
import gradio as gr

_env_session: Optional[CyberIncidentResponseEnvironment] = None
_last_obs_session = None

def format_telemetry(info: dict) -> str:
    """Formats the Sentinel telemetry dict into a clean string."""
    tel = info.get("sentinel_telemetry", {})
    if not tel: return "Waiting for first step..."
    
    return f"""
    ### 📡 Sentinel Risk Analysis
    - **Base Severity:** {tel.get('severity_base', 'low').upper()}
    - **Location Risk:** {tel.get('location_risk_multiplier', 1.0):.1f}x
    - **Role Impact:** {tel.get('role_impact_factor', 1.0):.1f}x
    - **Hygiene Penalty:** {tel.get('hygiene_penalty_level', 0.0):.2f}
    ---
    - **⚠️ Operational Damage:** {tel.get('operational_damage_score', 0.0):.2f}
    - **🛑 Total Downtime:** {tel.get('operational_downtime_mins', 0)} mins
    """

def format_progress(info: dict, done: bool = False) -> str:
    """Formats the Mission Progress display."""
    tel = info.get("sentinel_telemetry", {})
    idx = tel.get("scenario_index", 1)
    total = tel.get("total_scenarios", 1)
    if done or idx > total:
        return f"#### 🎯 Mission Progress: COMPLETED ({total}/{total})"
    percent = (idx / total) * 100
    return f"#### 🎯 Mission Progress: Scenario {idx} of {total} ({percent:.0f}%)"

def handle_reset(difficulty: str):
    global _env_session, _last_obs_session
    try:
        _env_session = CyberIncidentResponseEnvironment(task_difficulty=difficulty.lower())
        _last_obs_session = _env_session.reset()
        status = "✅ Environment reset successfully!"
        reward_info = "Reward: 0.01 | Done: False"
        
        info = {"sentinel_telemetry": {"scenario_index": 1, "total_scenarios": len(_env_session.scenarios)}}
        progress = format_progress(info)
        
        return status, reward_info, json.dumps({"observation": _last_obs_session.model_dump()}, indent=2), "Waiting for step...", progress
    except Exception as e:
        return f"🚨 Error during reset: {str(e)}", "Reward: 0.0 | Done: False", "{}", "Reset failed.", "#### 🎯 Mission Progress: N/A"

def handle_step(action: str):
    global _env_session, _last_obs_session
    if _env_session is None: return "⚠️ Please Reset first!", "", "{}", "", "#### 🎯 Mission Progress: N/A"
    try:
        action_obj = CIRAction(command=action.lower())
        _last_obs_session, reward, done, info = _env_session.step(action_obj)
        status = f"✅ Step complete! {'🏁 Done!' if done else ''}"
        reward_info = f"Reward: {reward.value:.4f} | Done: {done}"
        telemetry = format_telemetry(info)
        progress = format_progress(info, done=done)
        
        return status, reward_info, json.dumps({
            "obs": _last_obs_session.model_dump(), 
            "reward": reward.value, 
            "reasoning": reward.reasoning,
            "done": done,
            "info": info
        }, indent=2), telemetry, progress
    except Exception as e:
        return f"🚨 Runtime Error: {str(e)}", "", "{}", "Action failed.", "#### 🎯 Mission Progress: ERROR"

def handle_get_state():
    global _env_session, _last_obs_session
    if _env_session is None or _last_obs_session is None: return "⚠️ No session.", "", "{}", "", "#### 🎯 Mission Progress: N/A"
    return "✅ State retrieved!", f"Step: {_env_session.state.step_count}", json.dumps({"obs": _last_obs_session.model_dump()}, indent=2), "State refreshed.", format_progress(
        {"sentinel_telemetry": {"scenario_index": _env_session.current_idx + 1, "total_scenarios": len(_env_session.scenarios)}},
        done=(_env_session.current_idx >= len(_env_session.scenarios))
    )

def run_security_audit(difficulty: str, user_token: str, api_base: str, model_name: str) -> Generator[str, None, None]:
    log_queue = queue.Queue(); accumulated = []
    def _run():
        token = user_token.strip() or HF_TOKEN
        base_url = api_base.strip() or API_BASE_URL
        model = model_name.strip() or MODEL_NAME
        
        if not token:
            log_queue.put("❌ ERROR: HF_TOKEN / API Key is required.\n")
            log_queue.put("__DONE__"); return
        if OpenAI is None:
            log_queue.put("❌ ERROR: OpenAI library not found. Ensure `openai` is installed.\n")
            log_queue.put("__DONE__"); return
            
        try:
            client = OpenAI(base_url=base_url, api_key=token)
            # Connectivity check
            client.models.list()
        except Exception as e:
            log_queue.put(f"🚨 Network/Auth Error: {str(e)}\n")
            log_queue.put("__DONE__"); return

        tasks = [difficulty.lower()] if difficulty.lower() != "all" else ["easy", "medium", "hard"]
        
        for d in tasks:
            try:
                env = CyberIncidentResponseEnvironment(task_difficulty=d)
                log_queue.put(f"[START]\n# task=cyber-{d} env=cir-v1 model={model}\n")
                obs = env.reset()
                done = False; step = 0
                while not done:
                    step += 1
                    try:
                        res = client.chat.completions.create(
                            model=model,
                            messages=[
                                {"role":"system","content":"SOC Analyst. Respond with ACTION: <ignore|monitor|investigate|block|escalate>"},
                                {"role":"user","content":str(obs)}
                            ],
                            temperature=0.0, max_tokens=150
                        )
                        act_str = "monitor"
                        content = res.choices[0].message.content or ""
                        for line in content.splitlines():
                            if "ACTION:" in line.upper(): act_str = line.split(":")[-1].strip().lower()
                        
                        obs, reward, done, _ = env.step(CIRAction(command=act_str))
                        log_queue.put(f"[STEP] step={step} action={act_str} reward={reward.value:.4f} done={str(done).lower()}\n")
                    except Exception as step_e:
                        log_queue.put(f"⚠️ Step Failure: {str(step_e)}\n"); break
                log_queue.put(f"[END] score={env.compute_final_score():.4f}\n\n")
            except Exception as env_e:
                log_queue.put(f"🚨 Task Failure ({d}): {str(env_e)}\n")
        log_queue.put("__DONE__")

    threading.Thread(target=_run, daemon=True).start()
    yield "🚀 Starting Security Audit...\n\n"
    while True:
        try:
            line = log_queue.get(timeout=30)
            if line == "__DONE__": break
            accumulated.append(line); yield "".join(accumulated)
        except queue.Empty:
            yield "".join(accumulated) + "⚠️ Audit timeout or connection lost...\n"; break

# ── UI Aesthetics (Refinement) ──────────────────────────────────

with gr.Blocks(
    title="Cyber Incident Response — SOC Agent",
    theme=gr.themes.Soft(primary_hue="red", neutral_hue="slate"),
    css="""
    .container { max-width: 1100px; margin: auto; }
    .json-output { font-family: 'Courier New', monospace; font-size: 13px; background: #0b1117 !important; }
    .reward-badge { font-weight: bold; color: #ef4444; font-size: 20px; text-shadow: 0 0 10px rgba(239, 68, 68, 0.4); }
    .status-box { background: #1a1e26; border: 1px solid #30363d; padding: 10px; border-radius: 6px; }
    .telemetry-card { background: #0d1117; border-left: 4px solid #ef4444; padding: 15px; border-radius: 8px; }
    .progress-bar { background: #1a1e26; padding: 10px; border-radius: 8px; margin-bottom: 10px; border: 1px solid #ef4444; }
    footer { display: none !important; }
    """
) as demo:

    gr.Markdown("# 🛡️ Cyber Incident Response — SOC Agent")
    gr.Markdown("An **OpenEnv-compatible** RL environment for the **Meta OpenEnv Hackathon**. The agent triages SIEM alerts based on role, location, and risk metrics.")

    with gr.Accordion("🔗 Connect to this environment", open=False):
        gr.Markdown("""
```python
from client import CyberIncidentResponseEnv
from models import CIRAction
# Connect from any laptop/network using the HF Space URL
with CyberIncidentResponseEnv(base_url="https://mayank1337a-cyber-incident-response.hf.space") as env:
    result = await env.reset()
```
""")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ⚡ Quick Start")
            
            # Progress Tracker UI
            progress_disp = gr.Markdown("#### 🎯 Mission Progress: N/A", elem_classes=["progress-bar"])
            
            diff_dd = gr.Dropdown(
                choices=["Easy", "Medium", "Hard"], 
                value="Easy", 
                label="Threat Level",
                info="Changing the level automatically resets the session."
            )
            act_dd = gr.Dropdown(choices=["ignore", "monitor", "investigate", "block", "escalate"], value="monitor", label="SOC Action")
            with gr.Row():
                btn_step = gr.Button("▶ Step", variant="primary")
                btn_reset = gr.Button("🔄 Reset", variant="secondary")
                btn_state = gr.Button("📊 Get State")
            reward_disp = gr.Markdown("**Reward:** N/A | **Done:** False", elem_classes=["reward-badge"])
            status_disp = gr.Textbox(label="System Logs", value="Ready.", interactive=False, lines=2)

        with gr.Column(scale=1):
            gr.Markdown("### 📋 Raw JSON Response")
            json_out = gr.Code(label="", language="json", interactive=False, lines=18, elem_classes=["json-output"])

    with gr.Row():
        with gr.Column():
            with gr.Accordion("📡 Sentinel Insights (Process Supervision)", open=True):
                telemetry_disp = gr.Markdown("Waiting for first step...", elem_classes=["telemetry-card"])
                gr.Markdown("""
                ---
                #### 📖 Sentinel Legend
                - **Base Severity:** The intrinsic threat level of the incident type.
                - **Location Risk:** Multiplier (1.5x) applied if access originates from a `foreign` location.
                - **Role Impact:** Multiplier (1.4x) applied for `admin` or `system` account alerts.
                - **Hygiene Penalty:** Linear increase based on the user's historical `previous_flags`.
                """)
        with gr.Column():
            gr.Markdown("### 🤝 Contribute")
            gr.Markdown("OpenEnv environment: `Mayank1337A/Cyber-Incident-Response`.")

    with gr.Accordion("🔍 AI Sentinel Audit (LLM Agent)", open=False):
        gr.Markdown("Verify agent behavior by running an automated audit via your API key.")
        with gr.Row():
            with gr.Column(scale=1):
                a_token = gr.Textbox(label="API Key / HF Token", placeholder="sk-... or hf_...", type="password")
                
                with gr.Row():
                    a_preset = gr.Dropdown(
                        choices=["OpenAI", "HuggingFace", "OpenRouter"], 
                        value="OpenAI", 
                        label="Endpoint Preset"
                    )
                    a_model = gr.Textbox(label="Model Name", value="gpt-4o-mini", placeholder="e.g. gpt-4o")
                
                a_base = gr.Textbox(label="Base URL", value="https://api.openai.com/v1", placeholder="https://...")
                
                a_diff = gr.Dropdown(choices=["easy", "medium", "hard", "all"], value="easy", label="Audit Task Range")
                btn_audit = gr.Button("🚀 Run Benchmark", variant="primary")
            with gr.Column(scale=2):
                a_logs = gr.Textbox(label="Benchmark Logs", lines=12, interactive=False)

    def update_preset(preset):
        urls = {
            "OpenAI": "https://api.openai.com/v1",
            "HuggingFace": "https://api-inference.huggingface.co/v1",
            "OpenRouter": "https://openrouter.ai/api/v1"
        }
        models = {
            "OpenAI": "gpt-4o-mini",
            "HuggingFace": "Qwen/Qwen2.5-7B-Instruct",
            "OpenRouter": "google/gemini-2.0-flash-lite-001"
        }
        return urls.get(preset, "https://api.openai.com/v1"), models.get(preset, "gpt-4o-mini")

    a_preset.change(update_preset, [a_preset], [a_base, a_model])

    # Automatic Reset when difficulty is changed
    diff_dd.change(handle_reset, [diff_dd], [status_disp, reward_disp, json_out, telemetry_disp, progress_disp])
    
    btn_reset.click(handle_reset, [diff_dd], [status_disp, reward_disp, json_out, telemetry_disp, progress_disp])
    btn_step.click(handle_step, [act_dd], [status_disp, reward_disp, json_out, telemetry_disp, progress_disp])
    btn_state.click(handle_get_state, [], [status_disp, reward_disp, json_out, telemetry_disp, progress_disp])
    btn_audit.click(run_security_audit, [a_diff, a_token, a_base, a_model], [a_logs])

# ── MOUNT GRADIO LAST ──────────────────────────────────────────────────────────
app = gr.mount_gradio_app(app, demo, path="/")

def main():
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)

if __name__ == "__main__":
    main()
