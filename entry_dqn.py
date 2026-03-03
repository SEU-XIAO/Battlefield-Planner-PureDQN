import glob
import os

import numpy as np

from core.environment import GridEnvironment
from logic.dqn_agent import DQNAgent, STATE_DIM, build_state_features


TRAIN_SCENARIOS_DIR = "config/train_scenarios"
VAL_SCENARIOS_DIR = "config/val_scenarios"
DEFAULT_SCENARIO = "config/scenario.json"
MODEL_PATH = "dqn_model.pth"


def evaluate_policy(agent: DQNAgent, scenario_files: list[str], runs_per_scenario: int = 2, max_steps: int = 1200):
    success = 0
    total_steps = 0
    total_runs = 0

    for path in scenario_files:
        env = GridEnvironment(path, render_mode="ansi")
        for _ in range(runs_per_scenario):
            state, _ = env.reset()
            done = False
            steps = 0
            while not done and steps < max_steps:
                svec = build_state_features(env, state)
                action = agent.select_action(svec, epsilon=0.0, valid_actions=env.get_valid_actions())
                state, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                steps += 1

            if terminated:
                success += 1
            total_steps += steps
            total_runs += 1
        env.close()

    if total_runs == 0:
        return 0.0, float(max_steps)

    return success / total_runs, total_steps / total_runs


def main():
    np.random.seed(42)

    train_files = sorted(glob.glob(os.path.join(TRAIN_SCENARIOS_DIR, "*.json")))
    val_files = sorted(glob.glob(os.path.join(VAL_SCENARIOS_DIR, "*.json")))

    if not train_files:
        train_files = [DEFAULT_SCENARIO]
    if not val_files:
        val_files = [DEFAULT_SCENARIO]

    base_env = GridEnvironment(train_files[0], render_mode="ansi")
    agent = DQNAgent(state_dim=STATE_DIM, action_dim=base_env.action_space.n)
    base_env.close()

    if os.path.exists(MODEL_PATH):
        try:
            agent.load(MODEL_PATH)
            print(f"Loaded existing model: {MODEL_PATH}")
        except Exception as e:
            print(f"Failed to load model, train from scratch: {e}")

    max_episodes = 1200
    max_steps_per_episode = 1200
    warmup_steps = 1500
    update_every = 4

    epsilon_start = 1.0
    epsilon_final = 0.10
    epsilon_decay_steps = 360_000

    global_step = 0
    best_sr = 0.0
    best_steps = 1e9

    for ep in range(1, max_episodes + 1):
        scenario = train_files[(ep - 1) % len(train_files)]
        env = GridEnvironment(scenario, render_mode="ansi")

        state, _ = env.reset()
        done = False
        episode_reward = 0.0
        updates = 0

        for step in range(1, max_steps_per_episode + 1):
            epsilon = max(
                epsilon_final,
                epsilon_start - (epsilon_start - epsilon_final) * (global_step / epsilon_decay_steps),
            )

            svec = build_state_features(env, state)
            action = agent.select_action(svec, epsilon, valid_actions=env.get_valid_actions())
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            nvec = build_state_features(env, next_state)

            agent.replay.push(svec, action, reward, nvec, done)
            if global_step >= warmup_steps and global_step % update_every == 0:
                loss = agent.update()
                if loss is not None:
                    updates += 1

            state = next_state
            episode_reward += reward
            global_step += 1

            if done:
                break

        env.close()

        if ep % 10 == 0:
            print(
                f"Episode {ep}/{max_episodes} | Scenario {os.path.basename(scenario)} | "
                f"Steps {step} | Reward {episode_reward:.2f} | Eps {epsilon:.3f} | Updates {updates}"
            )

        if ep % 30 == 0:
            sr, avg_steps = evaluate_policy(agent, val_files, runs_per_scenario=2, max_steps=max_steps_per_episode)
            print(f"[Eval] Episode {ep} | Success {sr*100:.1f}% | AvgSteps {avg_steps:.1f}")

            if (sr > best_sr + 1e-6) or (abs(sr - best_sr) <= 1e-6 and avg_steps < best_steps):
                best_sr = sr
                best_steps = avg_steps
                agent.save(MODEL_PATH)
                print(f"[Checkpoint] Saved best model ({best_sr*100:.1f}%, {best_steps:.1f} steps)")

    if not os.path.exists(MODEL_PATH):
        agent.save(MODEL_PATH)
        print("Training finished, saved final model.")


if __name__ == "__main__":
    main()
