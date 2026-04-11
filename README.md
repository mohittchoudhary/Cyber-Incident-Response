---
title: Cyber Incident Response Agent
emoji: 🛡️
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
---

# 🛡️ Cyber Incident Response — SOC Agent RL Environment

> A production-grade **Reinforcement Learning environment** built on the 
> [OpenEnv](https://github.com/openenv) framework that simulates a real-world 
> Security Operations Center (SOC) triage pipeline.

## 🌟 Enhanced Features
- **Mission Progress Tracker:** Real-time UI indicator showing the current scenario index and completion status.
- **Fail-Safe Resilience:** Robust error handling for network latency, API timeouts, and environment-specific failures across both UI and CLI.
- **Process Supervision:** Detailed telemetry (Sentinel Insights) explaining the internal risk math for every agent action.
- **Deterministic Reward Matrix:** High-fidelity reward signals with human-readable reasoning to guide RL agents.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[RL Agent / LLM] -->|CIRAction| B(OpenEnv Server)
    B -->|Command| C{Cyber Env}
    C -->|Calculate| D[Risk Scoring Engine]
    D -->|Telemetry| E[Sentinel Insights]
    D -->|Logic| F[Reward Table]
    C -->|State| G[CIRObservation]
    G --> B
    F --> B
    E --> B
    B -->|Extended Obs| A
```

---

## 📁 Project Structure

```
openev-project/
├── Dockerfile              # Slim Docker image for deployment
├── README.md               # This file
├── pyproject.toml          # Project metadata & dependencies
├── openenv.yaml            # OpenEnv environment specification
├── models.py               # Pydantic models: CIRObservation, CIRAction...
├── inference.py            # Local LLM-powered Fast-Inference loop
├── server/
│   ├── app.py              # FastAPI + Gradio Interactive Dashboard
│   ├── environment.py      # Core RL Environment & Logic
│   └── requirements.txt    # Base pip dependencies
└── tasks/
    ├── easy.json           # Basic SOC scenarios
    ├── medium.json         # Nuanced role-based scenarios 
    └── hard.json           # Advanced Exfiltration and Ransomware
```

---

## ⚡ Quick Start

### 1. Install & Setup
```bash
git clone <repo-url> && cd Cyber-Incident-Response
uv venv && uv pip install -e ".[dev]"
export HF_TOKEN="your_token"
```

### 2. Launch Dashboard
```bash
uv run python server/app.py
```
Visit `http://localhost:7860` to see the **Mission Progress** engine in action.

### 3. Run Inference Benchmark
```bash
uv run python inference.py
```

---

## 🦾 Resilience & Error Handling

The **CIR-SOC** environment is built for production stability:
- **Pre-flight Checks:** Both the UI and `inference.py` perform connectivity tests before starting tasks.
- **Graceful Failover:** In the event of an API failure, the system falls back to a rule-based policy to prevent crash-loops.
- **Detailed Error Reporting:** Clear, human-readable error messages are displayed for network or authentication issues.

---

## 📡 Sentinel Telemetry (Process Supervision)

Provides a full logic breakdown in the `info` packet for every step. This allows for **Process Supervision** training:

| Metric | Factor | Description |
|--------|--------|-------------|
| **Location Risk** | 1.5x | Multiplier applied for non-standard geographic access. |
| **Role Impact** | 1.4x | Security scaling for high-privilege (Admin/System) accounts. |
| **Hygiene Penalty** | 0.1x | Linear penalty increase based on historical `previous_flags`. |

---

## 📄 License
Developed for the Meta OpenEnv Hackathon 2026.
