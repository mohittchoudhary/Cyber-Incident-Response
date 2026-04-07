---
title: Cyber Incident Response Agent Evaluator
emoji: 🛡️
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - cybersecurity
---

# Cyber Incident Response OpenEnv

A powerful OpenEnv-compliant simulation where AI agents navigate real-world Cyber Security Operations Center (SOC) workflows. The agent must evaluate alerts, track user roles, determine risk scores, and successfully contain threats without unjustifiably blocking low-risk users.

## The Environment Mechanics

### Observation Space
The state is represented by 8 features mimicking SIEM (Security Information and Event Management) system dashboards:
1. `alert_type` (str) - E.g., `suspicious_login`, `multiple_failed_logins`, `suspicious_file_access`, `data_exfiltration`.
2. `risk_score` (float) - Initial algorithmic threat score (0.0 - 1.0).
3. `user_role` (str) - E.g., `user`, `contractor`, `admin`.
4. `location` (str) - `local` or `foreign`.
5. `previous_flags` (int) - Number of historical flags for this user.
6. `time_of_day` (str) - `morning`, `afternoon`, `night`.
7. `history_length` (int) - Consecutive failed attempts on the current alert.
8. `last_action` (str) - The agent's previous action (if any).

### Action Space
The agent has five highly constrained commands to utilize depending on the observation:
1. `ignore` - Dismiss the alert.
2. `monitor` - Actively watch, waiting for more signals.
3. `investigate` - Dig deeper into the logs.
4. `block` - Disrupt access. (High penalty if used incorrectly on an admin).
5. `escalate` - Immediately raise to Senior IR Teams (Mandatory for exfiltration).

### Reward Function (0.0 - 1.0)
The environment calculates rewards based exactly on standard OpenEnv evaluating bounds:
- **Perfect Match:** 1.0 reward for choosing the optimal action.
- **Partial Credit:** 0.5 reward for safe/conservative plays (e.g. escalating when blocking was ideal).
- **Negligence:** 0.0 reward for ignoring high-risk events.
- **Catastrophic Failure:** 0.0 reward and immediate episode termination if the risk score breaches `0.95`.

Each misstep organically increases the `risk_score` and `previous_flags` by adding noise. The state transitions dynamically depending on how effectively the agent mitigates the threat.

---

## Running the Agent Evaluator (CLI)

> Note: To evaluate Hugging Face ecosystem models or OpenAI models natively, you will need to provide your API Key to the baseline inference script.

### 1. Build & Run the Container
The environment server runs seamlessly via docker.
```bash
docker build -t cyber_incident_response_env:latest .
docker run -p 8000:8000 cyber_incident_response_env:latest
```

### 2. Run Inference
In a separate terminal, deploy the agent eval loop. It connects to the web socket and sequentially iterates through `easy.json`, `medium.json`, and `hard.json` cases dynamically.

```bash
# Setup Virtual Environment
uv pip install -e .

# Configure Keys
export OPENAI_API_KEY="your_api_key_here"

# (Optional) Use OpenRouter or HF Serverless for alternative backends
export API_BASE_URL="https://openrouter.ai/api/v1" 

# Evaluate the model!
python inference.py
```

---

## Deploy to Hugging Face Spaces

This project is fully compliant with Hugging Face integration standard tooling.

```bash
openenv push --repo-id your-huggingface-username/cyber-incident-response
```
Once deployed, click on the **Web** tab in Hugging Face to manually debug the SIEM cases using OpenEnv's visual Playground.
