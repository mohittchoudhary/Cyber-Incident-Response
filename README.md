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

![SOC Dashboard](soc_visual.png)

> A production-grade **Reinforcement Learning environment** built on the 
> [OpenEnv](https://github.com/openenv) framework that simulates a real-world 
> Security Operations Center (SOC) triage pipeline.

## 🌟 Premium Features for Meta Hackathon
- **Process Supervision:** Detailed telemetry (Sentinel Insights) explaining the internal risk math for every agent action.
- **Deterministic Reward Matrix:** High-fidelity reward signals with human-readable reasoning to guide RL agents.
- **Multi-Turn Scenarios:** Dynamic escalation logic where risk increases if threats are ignored or monitored improperly.
- **Gradio + FastAPI Dashboard:** A high-polish web interface for manual evaluation and real-time visualization.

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
├── soc_visual.png          # Premium SOC Dashboard asset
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
Visit `http://localhost:7860` to see the **Sentinel Insights** engine in action.

### 3. Run Inference Benchmark
```bash
uv run python inference.py
```

---

## 📡 Sentinel Telemetry (Process Supervision)

Unlike simple RL environments, the **CIR-SOC** environment provides a full logic breakdown in the `info` packet for every step. This allows for **Process Supervision** training:

| Metric | Factor | Description |
|--------|--------|-------------|
| **Location Risk** | 1.5x | Multiplier applied for non-standard geographic access. |
| **Role Impact** | 1.4x | Security scaling for high-privilege (Admin/System) accounts. |
| **Hygiene Penalty** | 0.1x | Linear penalty increase based on historical `previous_flags`. |

---

## 🧩 Selection Criteria Alignment

- **Environment Complexity:** Features multi-turn risk escalation and deterministic user-role penalties.
- **Standardization:** Fully compliant with OpenEnv `Action/Observation` interfaces.
- **Visuals:** High-polish UI and structured logging for elite submission quality.

---

## 📄 License
Developed for the Meta OpenEnv Hackathon 2026.
