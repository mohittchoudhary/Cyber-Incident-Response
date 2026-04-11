# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
FastAPI application for the Cyber Incident Response Environment.
Now bundled with an interactive Gradio Frontend!
"""

import os
import sys
import json
import queue
import threading
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Global Environment properties
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError("openenv is required for the web interface.") from e

from fastapi import FastAPI
from models import CIRAction, CIRObservationExtended
from server.environment import MyEnvironment, CyberIncidentResponseEnvironment

app: FastAPI = create_app(
    MyEnvironment,
    CIRAction,
    CIRObservationExtended,
    env_name="cyber_incident_response_env",
    max_concurrent_envs=4,
)

# ── Gradio Logic ───────────────────────────────────────────────────────────────
import gradio as gr

_env_session = None
_last_obs_session = None

def handle_reset(difficulty: str):
    global _env_session, _last_obs_session
    _env_session = CyberIncidentResponseEnvironment(task_difficulty=difficulty.lower())
    _last_obs_session = _env_session.reset()
    status = "✅ Environment reset successfully!"
    reward_info = "Reward: 0.01 | Done: False"
    return status, reward_info, json.dumps({"observation": _last_obs_session.model_dump()}, indent=2)

def handle_step(action: str):
    global _env_session, _last_obs_session
    if _env_session is None: return "⚠️ Please Reset first!", "", "{}"
    try:
        action_obj = CIRAction(command=action.lower())
        _last_obs_session, reward, done, info = _env_session.step(action_obj)
        status = f"✅ Step complete! {'🏁 Done!' if done else ''}"
        reward_info = f"Reward: {reward.value:.4f} | Done: {done}"
        return status, reward_info, json.dumps({"obs": _last_obs_session.model_dump(), "reward": reward.value, "reasoning": reward.reasoning, "done": done}, indent=2)
    except Exception as e:
        return f"❌ Error: {str(e)}", "", "{}"

def handle_get_state():
    global _env_session, _last_obs_session
    if _env_session is None or _last_obs_session is None: return "⚠️ No session.", "", "{}"
    return "✅ State retrieved!", f"Step: {_last_obs_session.history_length}", json.dumps({"obs": _last_obs_session.model_dump()}, indent=2)

def run_security_audit(difficulty: str, user_token: str):
    log_queue = queue.Queue()
    accumulated = []
    
    def _run():
        token = user_token.strip() or HF_TOKEN
        if not token:
            log_queue.put("❌ ERROR: HF_TOKEN / OPENAI_API_KEY is required.\n")
            log_queue.put("__DONE__")
            return
        if OpenAI is None:
            log_queue.put("❌ ERROR: OpenAI library not found.\n")
            log_queue.put("__DONE__")
            return
            
        client = OpenAI(base_url=API_BASE_URL, api_key=token)
        tasks = [difficulty.lower()] if difficulty.lower() != "all" else ["easy", "medium", "hard"]
        
        for d in tasks:
            env = CyberIncidentResponseEnvironment(task_difficulty=d)
            log_queue.put(f"[START]\n# task=cyber-{d} env=cir-v1 model={MODEL_NAME}\n")
            obs = env.reset()
            done = False
            step = 0
            while not done:
                step += 1
                try:
                    res = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[{"role":"system","content":"SOC Analyst. Action: <ignore|monitor|investigate|block|escalate>"},{"role":"user","content":str(obs)}],
                        temperature=0.0, max_tokens=10
                    )
                    act_str = "monitor"
                    content = res.choices[0].message.content or ""
                    words = content.strip().lower().split()
                    if words and words[0] in ["ignore", "monitor", "investigate", "block", "escalate"]:
                        act_str = words[0]
                        
                    obs, reward, done, _ = env.step(CIRAction(command=act_str))
                    log_queue.put(f"[STEP] step={step} action={act_str} reward={reward.value:.4f} done={str(done).lower()}\n")
                except Exception as e:
                    log_queue.put(f"ERROR: {str(e)}\n")
                    break
            
            mean_score = sum(env.episode_rewards)/len(env.episode_rewards) if env.episode_rewards else 0.0
            log_queue.put(f"[END] score={mean_score:.4f}\n\n")
        log_queue.put("__DONE__")

    threading.Thread(target=_run, daemon=True).start()
    yield "🚀 Starting Security Audit...\n\n"
    while True:
        line = log_queue.get()
        if line == "__DONE__": break
        accumulated.append(line)
        yield "".join(accumulated)


with gr.Blocks(
    title="Cyber Incident Response — SOC Agent",
    theme=gr.themes.Monochrome(),
    css="""
    .container { max-width: 1100px; margin: auto; }
    .json-output { font-family: 'Courier New', monospace; font-size: 13px; background: #000 !important; color: #0f0 !important; }
    .reward-badge { font-weight: bold; color: #22c55e; font-size: 15px; }
    .status-box { background: #1a1e26; border: 1px solid #30363d; padding: 10px; border-radius: 6px; }
    footer { display: none !important; }
    """
) as demo:
    gr.Markdown("# 🛡️ Cyber Incident Response — SOC Agent")
    gr.Markdown("An **OpenEnv-compatible** SOC Environment. Respond to incidents with `ignore` • `monitor` • `investigate` • `block` • `escalate`")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ⚡ Intercept Dashboard")
            diff_dd = gr.Dropdown(choices=["Easy", "Medium", "Hard"], value="Easy", label="Threat Level")
            act_dd = gr.Dropdown(choices=["ignore", "monitor", "investigate", "block", "escalate"], value="monitor", label="SOC Response")
            with gr.Row():
                btn_step = gr.Button("▶ Execute", variant="primary")
                btn_reset = gr.Button("🔄 Reboot Sys", variant="secondary")
                btn_state = gr.Button("📊 Query DB")
            reward_disp = gr.Markdown("**Reward:** N/A | **Done:** False", elem_classes=["reward-badge"])
            status_disp = gr.Textbox(label="Status", value="Ready.", interactive=False, lines=2)

        with gr.Column(scale=1):
            gr.Markdown("### 📋 Terminal Output")
            json_out = gr.Code(label="", language="json", interactive=False, lines=15, elem_classes=["json-output"])

    with gr.Accordion("🔍 Automate SOC Audit (LLM Agent)", open=False):
        with gr.Row():
            with gr.Column(scale=1):
                a_token = gr.Textbox(label="API Base / HF Key", placeholder="sk-...", type="password")
                a_diff = gr.Dropdown(choices=["easy", "medium", "hard", "all"], value="easy", label="Scan Scope")
                btn_audit = gr.Button("🚀 Deploy Sentinel", variant="primary")
            with gr.Column(scale=2):
                a_logs = gr.Textbox(label="Sentinel Logs", lines=10, interactive=False)

    btn_reset.click(handle_reset, [diff_dd], [status_disp, reward_disp, json_out])
    btn_step.click(handle_step, [act_dd], [status_disp, reward_disp, json_out])
    btn_state.click(handle_get_state, [], [status_disp, reward_disp, json_out])
    btn_audit.click(run_security_audit, [a_diff, a_token], [a_logs])

# Mount Gradio instance cleanly at root
app = gr.mount_gradio_app(app, demo, path="/")

def main():
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)

if __name__ == '__main__':
    main()
