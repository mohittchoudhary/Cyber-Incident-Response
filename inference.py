"""
inference.py — Cyber Incident Response (SOC Agent)

Runs the Cyber Incident Response RL environment with an LLM-based agent and outputs
structured logs in the exact [START] / [STEP] / [END] OpenEnv format.

Includes a final benchmarking summary to demonstrate agent performance across difficulties.
"""

import os
import sys
from typing import List, Optional, Dict
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI
from server.environment import CyberIncidentResponseEnvironment
from models import CIRAction


# ── Configuration ──────────────────────────────────────────────────────────────

MODEL_NAME: str = os.environ.get("MODEL_NAME", "gpt-4o-mini")
API_BASE_URL: str = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")

VALID_ACTIONS = {"ignore", "monitor", "investigate", "block", "escalate"}

SYSTEM_PROMPT = """\
You are an expert Security Operations Center (SOC) Analyst performing incident triage.

You will be presented with a cyber alert containing a 'risk_score' (0.0 to 1.0).
Your task is to choose EXACTLY ONE action based on the following Sentinel Risk Brackets:

  - ignore      : Use if 'is_fp' is True (verified noise) or if risk is very low (< 0.1).
  - monitor     : Low risk (0.1 - 0.2). Keep track but no active intervention.
  - investigate : Medium risk (0.2 - 0.5). Needs closer inspection.
  - block       : High severity (0.5 - 0.8). Actively defend and block the threat.
  - escalate    : Critical issue (> 0.8) or Data Exfiltration. Escalate immediately.

Respond in this EXACT format (no extra text):
ACTION: <ignore|monitor|investigate|block|escalate>
REASON: <concise reasoning>
"""


# ── Logging helpers ────────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print("[START]", flush=True)
    print(f"# task={task} env={env} model={model}", flush=True)


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str],
) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.4f} "
        f"done={str(done).lower()} error={error or 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.4f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.4f} rewards={rewards_str}",
        flush=True,
    )


# ── LLM action extraction ──────────────────────────────────────────────────────

def parse_action(llm_response: str) -> str:
    """Extract action from LLM response. Falls back to 'monitor' on failure."""
    for line in llm_response.splitlines():
        line = line.strip()
        if line.upper().startswith("ACTION:"):
            candidate = line.split(":", 1)[1].strip().lower()
            if candidate in VALID_ACTIONS:
                return candidate
    # Fallback scan
    lower = llm_response.lower()
    for act in VALID_ACTIONS:
        if act in lower:
            return act
    return "monitor"


def call_llm(client: OpenAI, obs_prompt: str) -> str:
    """Call the LLM and return the raw text response."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": obs_prompt},
        ],
        temperature=0.0,
        max_tokens=150,
    )
    return response.choices[0].message.content or ""


def build_prompt(state) -> str:
    """Build the user-facing prompt from a CIRObservation."""
    return (
        f"=== AUTOMATED SOC ALERT (Step history length {state.history_length}) ===\n\n"
        f"ALERT TYPE    : {state.alert_type}\n"
        f"RISK SCORE    : {state.risk_score:.2f}\n"
        f"USER ROLE     : {state.user_role}\n"
        f"LOCATION      : {state.location}\n"
        f"PREVIOUS FLAGS: {state.previous_flags}\n"
        f"TIME OF DAY   : {state.time_of_day}\n\n"
        f"What is your SOC triage decision?"
    )


def fallback_action(state) -> str:
    """Rule-based fallback action if the LLM API fails, preventing a crash."""
    try:
        if state.alert_type == "data_exfiltration":
            return "escalate"
        if getattr(state, "risk_score", 0.0) > 0.8:
            return "block"
        return "monitor"
    except AttributeError:
        return "monitor"


# ── Main episode loop ──────────────────────────────────────────────────────────

def main() -> None:
    api_key = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: HF_TOKEN / OPENAI_API_KEY environment variable is required.", flush=True)
        sys.exit(1)

    try:
        client = OpenAI(base_url=API_BASE_URL, api_key=api_key)
        # Pre-flight connectivity/auth check
        client.models.list()
    except Exception as e:
        print(f"🚨 CONNECTION ERROR: Failed to reach {API_BASE_URL}.\nDetails: {str(e)}", flush=True)
        sys.exit(1)

    stats: Dict[str, dict] = {}
    tasks = ["easy", "medium", "hard"]
    for difficulty in tasks:
        TASK_NAME = f"cyber-incident-response-{difficulty}"
        env = CyberIncidentResponseEnvironment(task_difficulty=difficulty)
        log_start(task=TASK_NAME, env="cir-openenv-v1", model=MODEL_NAME)

        obs = env.reset()
        all_rewards: List[float] = []
        steps_taken: int = 0
        done: bool = False

        while not done:
            steps_taken += 1
            error_msg: Optional[str] = None
            action_str: str = "monitor"

            try:
                prompt = build_prompt(obs)
                raw_response = call_llm(client, prompt)
                action_str = parse_action(raw_response)
            except Exception as exc:
                error_msg = f"LLM Error: {str(exc)[:80]}".replace("\n", " ")
                action_str = fallback_action(obs)

            try:
                obs, reward, done, info = env.step(CIRAction(command=action_str))
                all_rewards.append(reward.value)
                log_step(steps_taken, action_str, reward.value, done, error_msg)
            except Exception as env_exc:
                log_step(steps_taken, "error", 0.01, True, str(env_exc)[:80])
                break

        final_score = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
        success: bool = final_score >= 0.70
        log_end(success, steps_taken, final_score, all_rewards)
        
        stats[difficulty] = {
            "score": final_score,
            "steps": steps_taken,
            "success": "PASS" if success else "FAIL"
        }

    # ── Final Professional Benchmarking Summary ──
    print("\n" + "="*45)
    print(f"🕵️ SENTINEL EVALUATION BENCHMARK: {MODEL_NAME}")
    print("="*45)
    print(f"{'DIFFICULTY':<12} | {'SCORE':<8} | {'STEPS':<6} | {'STATUS'}")
    print("-" * 45)
    for diff, data in stats.items():
        print(f"{diff.upper():<12} | {data['score']:.4f} | {data['steps']:<6} | {data['success']}")
    print("="*45 + "\n")


if __name__ == "__main__":
    main()
