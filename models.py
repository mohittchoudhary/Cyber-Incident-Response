from typing import Literal, Optional, Dict, Any
from pydantic import Field, BaseModel

class CIRAction(BaseModel):
    """Action for the Cyber Incident Response Environment."""

    command: Literal["ignore", "monitor", "investigate", "block", "escalate"] = Field(
        ..., description="The action to take in response to the cyber incident."
    )

class CIRObservation(BaseModel):
    """Observation from the Cyber Incident Response Environment."""

    alert_type: str = Field(..., description="Type of alert")
    risk_score: float = Field(..., description="Current risk score from 0.0 to 1.0")
    user_role: str = Field(..., description="Role of the user involved")
    location: str = Field(..., description="Location of the user")
    previous_flags: int = Field(..., description="Number of previous flags")
    time_of_day: str = Field(..., description="Time of day")
    history_length: int = Field(..., description="Length of history/attempts on current case")
    last_action: Optional[str] = Field(default=None, description="Last action taken on this case")
    best_action: Optional[str] = Field(default=None, description="Debug info if needed")


class CIRReward(BaseModel):
    """Reward signal with human-readable reasoning for transparency."""
    value: float = Field(..., description="Reward value normalized to [0.01, 1.00].")
    reasoning: str = Field(..., description="Explanation of why this reward was assigned.")


class CIRObservationExtended(CIRObservation):
    """Superset of CIRObservation used for HTTP transport via OpenEnv server."""
    reward: Optional[float] = Field(None, description="Step reward value.")
    reward_reasoning: Optional[str] = Field(None, description="Reward explanation.")
    done: Optional[bool] = Field(None, description="Whether the episode has ended.")
    info: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Diagnostic metadata including Sentinel telemetry (location_risk, role_impact, hygiene_multiplier)."
    )

# Fast API requires these aliases explicitly.
MyAction = CIRAction
MyObservation = CIRObservationExtended
