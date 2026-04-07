# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
FastAPI application for the Cyber Incident Response Env Environment.
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import CIRAction, CIRObservation
    from .environment import CyberIncidentResponseEnvironment
except ImportError:
    from models import CIRAction, CIRObservation
    from server.environment import CyberIncidentResponseEnvironment


app = create_app(
    CyberIncidentResponseEnvironment,
    CIRAction,
    CIRObservation,
    env_name="cyber_incident_response_env",
    max_concurrent_envs=1,
)


def main():
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)

if __name__ == '__main__':
    main()
