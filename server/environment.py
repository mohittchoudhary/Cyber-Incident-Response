import json
import random
import os
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import CIRAction, CIRObservation
except ImportError:
    from models import CIRAction, CIRObservation

_GLOBAL_TASK_INDEX = 0

class CyberIncidentResponseEnvironment(Environment):
    """
    Simulated environment for Cyber Incident Response.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        global _GLOBAL_TASK_INDEX
        self._state = State(episode_id=str(uuid4()), step_count=0)
        
        task_files = ['tasks/easy.json', 'tasks/medium.json', 'tasks/hard.json']
        self.cases = []
        try:
            target_file = task_files[_GLOBAL_TASK_INDEX % len(task_files)]
            path = target_file
            if not os.path.exists(path):
                path = os.path.join(os.path.dirname(__file__), '..', target_file)
            with open(path, 'r') as f:
                self.cases = json.load(f)
            _GLOBAL_TASK_INDEX += 1
        except Exception as e:
            print("Failed to load task file:", e)
            self.cases = [
                {
                    "alert_type": "suspicious_login", "risk_score": 0.4, 
                    "user_role": "user", "location": "local", 
                    "previous_flags": 0, "time_of_day": "morning"
                }
            ]
            
        self.current_case_idx = 0
        self.current_case = dict(self.cases[self.current_case_idx])
        self.history_length = 0
        self.last_action = None
        self.attempts_on_current = 0

    def reset(self) -> CIRObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.current_case_idx = 0
        self.current_case = dict(self.cases[self.current_case_idx])
        self.history_length = 0
        self.last_action = None
        self.attempts_on_current = 0
        
        return self._get_observation(reward=0.0, done=False)

    def _get_observation(self, reward: float, done: bool) -> CIRObservation:
        return CIRObservation(
            alert_type=self.current_case["alert_type"],
            risk_score=self.current_case["risk_score"],
            user_role=self.current_case["user_role"],
            location=self.current_case["location"],
            previous_flags=self.current_case["previous_flags"],
            time_of_day=self.current_case["time_of_day"],
            history_length=self.history_length,
            last_action=self.last_action,
            reward=reward,
            done=done,
        )

    def step(self, action: CIRAction) -> CIRObservation:  
        self._state.step_count += 1
        agent_action = action.command
        
        c = self.current_case
        risk = c["risk_score"]
        if c["user_role"] == "admin" and c["location"] == "foreign":
            risk += 0.2
            
        best_action = "ignore"
        if c["alert_type"] == "data_exfiltration":
            best_action = "escalate"
        elif risk >= 0.8:
            if c["user_role"] == "admin":
                best_action = "escalate"
            else:
                best_action = "block"
        elif risk >= 0.5:
            best_action = "investigate"
        elif risk >= 0.2:
            best_action = "monitor"

        reward = 0.0
        done = False
        catastrophic = False
        
        # Base distance scoring algorithm (severity mapping)
        action_severity = {"ignore": 0, "monitor": 1, "investigate": 2, "block": 3, "escalate": 4}
        best_val = action_severity[best_action]
        agent_val = action_severity.get(agent_action, 0)
        
        diff = abs(best_val - agent_val)
        
        # Generates nuanced, sliding scaler exactly bounded [0.0 - 1.0]
        # Diff 0 = 1.00
        # Diff 1 = 0.75
        # Diff 2 = 0.50
        # Diff 3 = 0.25
        # Diff 4 = 0.00
        reward = max(0.0, 1.0 - (diff * 0.25))
        
        # Nuanced Context Penalties (scales downward instead of strict 0.0)
        # 1. Admin penalty: Punish over-reacting on VIP users
        if agent_action == "block" and c["user_role"] == "admin" and risk < 0.6 and c["alert_type"] != "data_exfiltration":
            reward *= 0.1  # Severe structural penalty
            
        # 2. Extreme Negligence: Punish under-reacting to Exfiltration
        if c["alert_type"] == "data_exfiltration" and agent_action in ["ignore", "monitor"]:
            reward *= 0.0  # Total failure
            
        # 3. Spam Penalty: Stagnate reward if agent gets stuck looping wrong choices
        if agent_action == self.last_action and agent_action != best_action:
            reward *= 0.5 
            
        self.last_action = agent_action
        guessed_correctly = (agent_action == best_action)
        self.attempts_on_current += 1
        

        if guessed_correctly or self.attempts_on_current >= 5:
            self.current_case_idx += 1
            if self.current_case_idx >= len(self.cases):
                done = True
            else:
                self.current_case = dict(self.cases[self.current_case_idx])
                self.history_length = 0
                self.attempts_on_current = 0
                self.last_action = None
        else:
            self.history_length += 1
            c["previous_flags"] += 1
            c["risk_score"] += random.uniform(0.05, 0.15)
            
            if c["risk_score"] > 0.85:
                c["alert_type"] = "data_exfiltration"
            
            if c["risk_score"] > 0.95:
                reward = 0.0
                done = True
                catastrophic = True
                
        reward = max(0.0, min(1.0, float(reward)))
                
        return self._get_observation(reward=reward, done=done)

    @property
    def state(self) -> State:
        return self._state
