"""
inference.py — Cyber Incident Response (SOC Agent)

Runs the Cyber Incident Response RL environment with an LLM-based agent and outputs
structured logs in the exact [START] / [STEP] / [END] OpenEnv format.

Environment variables:
    HF_TOKEN       (required)  — HuggingFace token used as API key
    API_BASE_URL   (optional)  — Inference endpoint (default: https://api.openai.com/v1)
    MODEL_NAME     (optional)  — Model to use (default: gpt-4o-mini)
"""

import os
import sys
from typing import List, Optional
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

You will be presented with a cyber alert.
Your task is to choose EXACTLY ONE action from the following list:

  - ignore      : The alert is clearly a false positive.
  - monitor     : Minor risk. Keep track but no active intervention.
  - investigate : Medium risk anomaly. Needs closer inspection.
  - block       : High severity incident. Actively defend and block the threat.
  - escalate    : Critical issue or Data Exfiltration. Escalate to the response team immediately.

Decision heuristics:
  - If Alert Type is "data_exfiltration" → always escalate.
  - High risk score (> 0.8) → block (or escalate if critical).
  - Do not arbitrarily block Admin users on low/medium risk.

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
        if getattr(state, "risk_score", 0.0) > 0.5:
            return "investigate"
        if getattr(state, "risk_score", 0.0) > 0.2:
            return "monitor"
        return "ignore"
    except AttributeError:
        return "monitor"


# ── Main episode loop ──────────────────────────────────────────────────────────

def main() -> None:
    api_key = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: HF_TOKEN environment variable is required.", flush=True)
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=api_key)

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

            # 1) Try to use LLM for action selection
            try:
                prompt = build_prompt(obs)
                raw_response = call_llm(client, prompt)
                action_str = parse_action(raw_response)
            except Exception as exc:
                error_msg = f"LLM Error: {str(exc)[:80]}".replace("\n", " ")
                action_str = fallback_action(obs)

            # 2) Execute action in Environment
            try:
                action = CIRAction(command=action_str)
                obs, reward, done, info = env.step(action)

                all_rewards.append(reward.value)

                log_step(
                    step=steps_taken,
                    action=action_str,
                    reward=reward.value,
                    done=done,
                    error=error_msg,
                )

            except Exception as env_exc:
                error_msg = f"Env Error: {str(env_exc)[:80]}".replace("\n", " ")
                log_step(
                    step=steps_taken,
                    action="error",
                    reward=0.01,
                    done=True,
                    error=error_msg,
                )
                all_rewards.append(0.01)
                break

        # Assuming environment has no `compute_final_score`, we calculate mean:
        # (Though we can just dynamically aggregate rewards)
        final_score = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
        success: bool = final_score >= 0.60

        log_end(
            success=success,
            steps=steps_taken,
            score=final_score,
            rewards=all_rewards,
        )


if __name__ == "__main__":
    main()
