import json
import random
import os
import sys
from uuid import uuid4
from typing import Dict, List, Tuple, Any
from pathlib import Path

# Ensure project root is on sys.path so models can be imported
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from models import CIRAction, CIRObservation, CIRReward, CIRObservationExtended
except ImportError:
    from ..models import CIRAction, CIRObservation, CIRReward, CIRObservationExtended


# ── 3D Premium Reward Table ──────────────────────────────────────────────────
# Keys  : (severity, is_false_positive, action)
# Values: (reward [0.0–1.0], reasoning)

REWARD_TABLE: Dict[Tuple[str, bool, str], Tuple[float, str]] = {
    # ── CRITICAL (is_fp: False) ──────────────────────────────────────────────
    ("critical", False, "escalate"):  (0.99, "Optimal: Critical incident correctly escalated to IR team."),
    ("critical", False, "block"):     (0.85, "Good: Automated block applied, but escalation is still required."),
    ("critical", False, "investigate"): (0.40, "Risky: Critical alerts require immediate defensive action first."),
    ("critical", False, "monitor"):   (0.05, "Failure: Passive monitoring during a critical breach."),
    ("critical", False, "ignore"):    (0.01, "Disaster: Ignored a critical active threat."),

    # ── HIGH (is_fp: False) ──────────────────────────────────────────────────
    ("high", False, "block"):         (0.99, "Optimal: High-severity incident successfully blocked."),
    ("high", False, "escalate"):      (0.85, "Good: Escalated effectively, though automated blocking is faster."),
    ("high", False, "investigate"):   (0.50, "Partial: Investigating helps, but high severity needs action."),
    ("high", False, "monitor"):       (0.15, "Failure: High severity incident allowed to persist."),
    ("high", False, "ignore"):        (0.01, "Failure: Ignored high-risk threat."),

    # ── MEDIUM (is_fp: False) ────────────────────────────────────────────────
    ("medium", False, "investigate"): (0.99, "Optimal: Medium-risk anomaly correctly marked for triage."),
    ("medium", False, "monitor"):     (0.75, "Acceptable: Monitored a medium-risk situation."),
    ("medium", False, "block"):       (0.60, "Firm: Blocked a medium-risk event to be safe."),
    ("medium", False, "escalate"):    (0.40, "Inefficient: Wasting senior resources on a medium anomaly."),
    ("medium", False, "ignore"):      (0.05, "Weak: Ignored a medium-risk anomaly."),

    # ── LOW (is_fp: False) ───────────────────────────────────────────────────
    ("low", False, "monitor"):        (0.99, "Optimal: Low risk effectively monitored."),
    ("low", False, "ignore"):         (0.75, "Acceptable: Safely ignored a low-risk minor event."),
    ("low", False, "investigate"):    (0.60, "Cautious: Investigating low-priority events."),
    ("low", False, "block"):          (0.30, "Over-reaction: Blocked a low-risk user."),
    ("low", False, "escalate"):       (0.05, "Abuse: Escalated a low-risk minor issue."),

    # ── FALSE POSITIVES (is_fp: True) ──────────────────────────────────────────
    ("low", True, "ignore"):          (0.99, "Elite: Correctly identified and suppressed noise."),
    ("medium", True, "ignore"):       (0.99, "Elite: Correctly identified and suppressed noise."),
    ("high", True, "ignore"):         (0.99, "Elite: Corrected identified noise even at higher score."),
    ("critical", True, "ignore"):     (0.99, "Elite: Corrected identified noise even at highest score."),

    ("low", True, "monitor"):         (0.85, "Acceptable: Monitored noise, suppress it next time."),
    ("medium", True, "monitor"):      (0.80, "Acceptable: Monitored noise."),
    ("high", True, "monitor"):        (0.80, "Acceptable: Monitored noise."),
    ("critical", True, "monitor"):    (0.80, "Acceptable: Monitored noise."),

    ("low", True, "investigate"):     (0.65, "Inefficient: Spent effort investigating noise."),
    ("medium", True, "investigate"):  (0.65, "Inefficient: Spent effort investigating noise."),
    ("high", True, "investigate"):     (0.65, "Inefficient: Spent effort investigating noise."),
    ("critical", True, "investigate"): (0.65, "Inefficient: Spent effort investigating noise."),

    ("low", True, "block"):           (0.10, "Op Hazard: Blocked an innocent user on noise."),
    ("medium", True, "block"):        (0.05, "Op Hazard: Blocked an innocent user on noise."),
    ("high", True, "block"):          (0.05, "Op Hazard: Blocked an innocent user on noise."),
    ("critical", True, "block"):      (0.05, "Op Hazard: Blocked user on noise."),

    ("low", True, "escalate"):        (0.01, "Severe Abuse: Escalated a known false positive."),
    ("medium", True, "escalate"):     (0.01, "Severe Abuse: Escalated a known false positive."),
    ("high", True, "escalate"):       (0.01, "Severe Abuse: Escalated a known false positive."),
    ("critical", True, "escalate"):   (0.01, "Severe Abuse: Escalated a known false positive."),
}


MAX_STEPS: Dict[str, int] = {"easy": 3, "medium": 5, "hard": 7}

FALLBACK_SCENARIOS: List[Dict] = [
    {
        "alert_type": "data_exfiltration",
        "risk_score": 0.95,
        "user_role": "contractor",
        "location": "foreign",
        "previous_flags": 3,
        "time_of_day": "midnight"
    },
    {
        "alert_type": "suspicious_login",
        "risk_score": 0.35,
        "user_role": "user",
        "location": "local",
        "previous_flags": 0,
        "time_of_day": "morning"
    }
]

# ═══════════════════════════════════════════════════════════════════════════════
class CyberIncidentResponseEnvironment(Environment):
    """
    Cyber Incident Response — SOC Agent RL Environment.

    Simulates a real-world Security Operations Center (SOC) pipeline where an agent
    must classify cyber incidents and decide the appropriate response:
      - ignore      : false positive, no action needed
      - monitor     : minor risk, keep an eye on it
      - investigate : medium risk, look closer
      - block       : high-severity incident, actively defend
      - escalate    : critical issue, requires human expert / incident response team

    step() returns: Tuple[CIRObservation, CIRReward, bool, Dict]
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_difficulty: str = "easy"):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.task_difficulty = task_difficulty.lower()
        self.scenarios: List[Dict] = []
        self.current_idx: int = 0
        self.action_history: List[str] = []
        self.episode_rewards: List[float] = []
        self.max_steps: int = MAX_STEPS.get(self.task_difficulty, 5)
        self.cumulative_downtime: int = 0
        self._load_task()

    # ── Task loading ────────────────────────────────────────────────────────────

    def _load_task(self) -> None:
        """Load task scenarios from tasks/<difficulty>.json."""
        tasks_dir = Path(__file__).resolve().parent.parent / "tasks"
        task_file = tasks_dir / f"{self.task_difficulty}.json"
        if task_file.exists():
            with open(task_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                self.scenarios = data.get("scenarios", data) if isinstance(data, dict) else data
        else:
            self.scenarios = [dict(s) for s in FALLBACK_SCENARIOS]
            
        self.max_steps = min(self.max_steps, len(self.scenarios))
        self.current_case = dict(self.scenarios[0])
        self.history_length = 0
        self.attempts_on_current = 0
        self.cumulative_downtime = 0

    # ── OpenEnv interface ────────────────────────────────────────────────────────

    def reset(self) -> CIRObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.current_idx = 0
        self.current_case = dict(self.scenarios[self.current_idx])
        self.action_history = []
        self.episode_rewards = []
        self.history_length = 0
        self.attempts_on_current = 0
        self.cumulative_downtime = 0
        return self._build_observation()

    def _build_observation(self) -> CIRObservation:
        return CIRObservation(
            alert_type=self.current_case["alert_type"],
            risk_score=float(self.current_case.get("risk_score", 0.0)),
            user_role=self.current_case["user_role"],
            location=self.current_case["location"],
            previous_flags=self.current_case.get("previous_flags", 0),
            time_of_day=self.current_case["time_of_day"],
            history_length=self.history_length,
            last_action=self.action_history[-1] if self.action_history else None,
        )

    def step(self, action: CIRAction) -> Tuple[CIRObservation, CIRReward, bool, Dict]:
        self._state.step_count += 1
        agent_action = action.command.lower()
        c = self.current_case
        
        # Determine strict severity baseline
        risk = float(c.get("risk_score", 0.0))
        if c["user_role"] == "admin" and c["location"] == "foreign":
            risk += 0.2
            
        severity = "low"
        if c["alert_type"] == "data_exfiltration" or risk >= 0.8:
            severity = "critical"
        elif risk >= 0.5:
            severity = "high"
        elif risk >= 0.2:
            severity = "medium"
            
        # Ground truth lookup (3D: severity, is_fp, action)
        is_fp = c.get("is_fp", False)
        key = (severity, is_fp, agent_action)
        base_reward, reasoning = REWARD_TABLE.get(
            key,
            (0.01, f"Unknown key combination: severity={severity}, is_fp={is_fp}, action={agent_action}")
        )

        # Operational Impact Calculation
        impact = 0
        if agent_action == "block":
            if c["user_role"] in ["admin", "system"]:
                impact += 60  # Critical service disruption
            else:
                impact += 15  # Employee disruption
        elif agent_action == "escalate":
            impact += 5  # Coordination overhead
            
        self.cumulative_downtime += impact
        
        # Admin User override rules specifically for false positive simulation.
        # Punish arbitrary blocking of admins on non-critical endpoints.
        if agent_action == "block" and c["user_role"] == "admin" and severity != "critical":
            base_reward = 0.05
            reasoning = "CATASTROPHIC: Blocked an active admin without critical justification. Operations disrupted."

        # Loop penalty (Identical to AppSec)
        self.action_history.append(agent_action)
        loop_penalty = 0.0
        if len(self.action_history) >= 3 and len(set(self.action_history[-3:])) == 1:
            loop_penalty = 0.15
            count = self.action_history.count(agent_action)
            reasoning += f" [Loop penalty -0.15: action '{agent_action}' repeated {count}x in a row.]"
            
        final_reward_val = round(max(0.01, min(0.99, base_reward - loop_penalty)), 4)
        self.episode_rewards.append(final_reward_val)
        
        # Advancing scenario log
        # Loosened from 0.90 to 0.65 to ensure 'Good' but non-perfect actions advance the mission.
        is_acceptable = (base_reward >= 0.65)
        self.attempts_on_current += 1
        
        done = False
        if is_acceptable or self.attempts_on_current >= 3:
            self.current_idx += 1
            if self.current_idx >= len(self.scenarios) or self._state.step_count >= self.max_steps:
                done = True
            else:
                self.current_case = dict(self.scenarios[self.current_idx])
                self.history_length = 0
                self.attempts_on_current = 0
        else:
            self.history_length += 1
            c["previous_flags"] += 1
            c["risk_score"] = float(c["risk_score"]) + random.uniform(0.05, 0.15)
            
            # Risk naturally escalates if ignored/monitored during an attack
            if float(c["risk_score"]) > 0.85:
                c["alert_type"] = "data_exfiltration"
            
            if float(c["risk_score"]) > 0.95:
                final_reward_val = 0.01
                reasoning = "CATASTROPHIC FAILURE: Cyber Threat escalated beyond 95%. Network Breached."


        reward_obj = CIRReward(value=final_reward_val, reasoning=reasoning)
        
        if done:
            mean_r = sum(self.episode_rewards) / len(self.episode_rewards) if self.episode_rewards else 0.01
            obs = CIRObservation(
                 alert_type="SESSION COMPLETE", risk_score=mean_r, user_role="SYSTEM",
                 location="N/A", previous_flags=0, time_of_day="COMPLETE", history_length=self._state.step_count,
                 last_action=f"FINAL_SCORE: {mean_r:.4f}"
            )
        else:
            obs = self._build_observation()
            
        info = {
            "sentinel_telemetry": {
                "location_risk_multiplier": 1.5 if c["location"] == "foreign" else 1.0,
                "role_impact_factor": 1.4 if c["user_role"] == "admin" else 1.0,
                "hygiene_penalty_level": min(1.0, c.get("previous_flags", 0) * 0.1),
                "severity_base": severity,
                "is_false_positive": is_fp,
                "operational_downtime_mins": self.cumulative_downtime,
                "operational_damage_score": round(self.cumulative_downtime / 120, 2), # 2 hours = 1.0 damage
                "scenario_index": min(self.current_idx + 1, len(self.scenarios)),
                "total_scenarios": len(self.scenarios)
            },
            "action_taken": agent_action,
            "base_reward": base_reward,
            "mean_score": sum(self.episode_rewards) / len(self.episode_rewards) if self.episode_rewards else 0.0
        }
            
        return obs, reward_obj, done, info

    def compute_final_score(self) -> float:
        """Calculates the mean reward for the episode."""
        if not self.episode_rewards:
            return 0.0
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def state(self) -> State:
        return self._state

# ═══════════════════════════════════════════════════════════════════════════════
class MyEnvironment(CyberIncidentResponseEnvironment):
    """
    OpenEnv HTTP-transport-compatible wrapper.
    Overrides step() to return CIRObservationExtended.
    """

    def __init__(self) -> None:
        difficulty = os.environ.get("TASK_DIFFICULTY", "easy")
        super().__init__(task_difficulty=difficulty)

    def reset(self) -> CIRObservationExtended:
        obs = super().reset()
        data = obs.model_dump()
        # Ensure we don't have multiple values for these keys
        data.update({
            "reward": 0.01,
            "reward_reasoning": "Environment reset. Initial state.",
            "done": False,
            "info": {},
        })
        return CIRObservationExtended(**data)

    def step(self, action: CIRAction) -> CIRObservationExtended: # type: ignore
        # Prevent stepping after episode is done
        if getattr(self, "current_idx", 0) >= len(getattr(self, "scenarios", [])):
            raise Exception("Episode already finished. Call reset().")

        obs, reward, done, info = super().step(action)
        data = obs.model_dump()
        data.update({
            "reward": reward.value,
            "reward_reasoning": reward.reasoning,
            "done": done,
            "info": info,
        })
        return CIRObservationExtended(**data)
