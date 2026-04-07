import random
import os
import traceback
from client import CyberIncidentResponseEnv
from models import CIRAction

from openai import OpenAI

def get_action_from_llm(state, client, model_name):
    try:
        prompt = f"""
You are a SOC Analyst.

Alert: {state.alert_type}
Risk: {state.risk_score}
Role: {state.user_role}
Location: {state.location}
Flags: {state.previous_flags}
Unresolved steps: {state.history_length}

Rules:
- data_exfiltration → escalate
- risk > 0.8 → block or escalate
- avoid blocking low-risk admins

Respond with ONLY ONE WORD:
ignore, monitor, investigate, block, escalate
"""
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=5,
        )
        output = response.choices[0].message.content.strip().lower().split()[0]
        if output in ["ignore", "monitor", "investigate", "block", "escalate"]:
            return output, None
        else:
            return None, f"invalid_action_format"
    except Exception as e:
        return None, str(e).replace("\n", "_").replace(" ", "_")

def fallback_policy(state):
    if state.alert_type == "data_exfiltration":
        return "escalate"
    if state.risk_score > 0.8:
        return "block"
    if state.risk_score > 0.5:
        return "investigate"
    if state.risk_score > 0.2:
        return "monitor"
    return "ignore"

def run_env(task_file):

    hf_token = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY") 
    if not hf_token:
        hf_token = "dummy"
        
    api_base_url = os.getenv("API_BASE_URL") or "https://api.openai.com/v1"
    model_name = os.getenv("MODEL_NAME") or "gpt-4o-mini"

    local_image = os.getenv("LOCAL_IMAGE_NAME")

    client = OpenAI(base_url=api_base_url, api_key=hf_token)

    task_name = os.path.basename(task_file).replace('.json', '')
    env_name = "cyber-incident-response-env"

    print(f"[START] task={task_name} env={env_name} model={model_name}", flush=True)

    done = False
    step = 0
    rewards = []
    success = True
    score = 0.0

    try:
        if local_image:
            env_context = CyberIncidentResponseEnv.from_docker_image(local_image).sync()
        else:
            env_context = CyberIncidentResponseEnv(base_url="http://localhost:8000").sync()

        with env_context as env:
            res = env.reset()
            state = res.observation
            done = res.done

            while not done:
                step += 1

                action, err = get_action_from_llm(state, client, model_name)
                
                error_str = "null"
                if err is not None:
                    error_str = err

                if action is None:
                    action = fallback_policy(state)

                res = env.step(CIRAction(command=action))
                state = res.observation
                reward = res.reward
                done = res.done
                
                rewards.append(f"{reward:.2f}")

                if reward <= 0.0 and done:
                    success = False

                print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_str}", flush=True)

        if rewards:
            score = sum(float(r) for r in rewards) / len(rewards)
            score = min(max(score, 0.0), 1.0)
            if score < 0.5:
                success = False

    except Exception as e:
        success = False
        err_msg = str(e) or type(e).__name__
        print(f"[STEP] step={step} action=none reward=0.00 done=true error={err_msg.replace(' ', '_').replace(chr(10), '_')}", flush=True)
    finally:
        rew_str = ",".join(rewards) if rewards else "0.00"
        print(f"[END] success={str(success).lower()} steps={step} score={score:.3f} rewards={rew_str}", flush=True)

if __name__ == "__main__":
    random.seed(42)
    run_env("tasks/easy.json")
    run_env("tasks/medium.json")
    run_env("tasks/hard.json")
