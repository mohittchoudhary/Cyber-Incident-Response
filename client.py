# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Cyber Incident Response Env Environment Client."""

from typing import Dict, Any

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import CIRAction, CIRObservationExtended
except ImportError:
    from models import CIRAction, CIRObservationExtended
 

class CyberIncidentResponseEnv(
    EnvClient[CIRAction, CIRObservationExtended, State]
):
    """Client for the Cyber Incident Response Env Environment."""

    def _step_payload(self, action: CIRAction) -> Dict[str, Any]:
        return {
            "command": action.command,
        }

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[CIRObservationExtended]:
        obs_data = payload.get("observation", {})
        observation = CIRObservationExtended(
            alert_type=obs_data.get("alert_type", ""),
            risk_score=obs_data.get("risk_score", 0.0),
            user_role=obs_data.get("user_role", ""),
            location=obs_data.get("location", ""),
            previous_flags=obs_data.get("previous_flags", 0),
            time_of_day=obs_data.get("time_of_day", ""),
            history_length=obs_data.get("history_length", 0),
            last_action=obs_data.get("last_action"),
            best_action=obs_data.get("best_action"),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            reward_reasoning=obs_data.get("reward_reasoning"),
            info=obs_data.get("info", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
