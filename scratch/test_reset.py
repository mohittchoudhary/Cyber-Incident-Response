import os
import sys
from pathlib import Path

# Add project root to sys.path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from server.environment import MyEnvironment

def test_reset():
    print("Initializing environment...")
    try:
        env = MyEnvironment()
        print("Initial state count:", env.state.step_count)
        print("Calling reset()...")
        obs = env.reset()
        print("Reset successful!")
        print("Observation:", obs.model_dump())
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_reset()
