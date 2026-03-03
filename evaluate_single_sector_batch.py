import argparse
import glob
import os

import numpy as np

from core.environment import GridEnvironment
from logic.dqn_agent import DQNAgent, STATE_DIM, build_state_features


def count_abab_oscillation(path_positions: list[tuple[int, int]]) -> int:
    if len(path_positions) < 4:
        return 0

    count = 0
    for i in range(3, len(path_positions)):
        a0, b0, a1, b1 = (
            path_positions[i - 3],
            path_positions[i - 2],
            path_positions[i - 1],
            path_positions[i],
        )
        if a0 == a1 and b0 == b1 and a0 != b0:
            count += 1
    return count


def evaluate_one_scenario(model_path: str, scenario_path: str, runs: int, max_steps: int):
    env = GridEnvironment(scenario_path=scenario_path, render_mode="ansi")
    agent = DQNAgent(state_dim=STATE_DIM, action_dim=env.action_space.n)
    agent.load(model_path)

    success_count = 0
    step_list = []
    max_risk_list = []
    avg_risk_list = []
    abab_count_list = []
    oscillation_run_count = 0

    for _ in range(runs):
        state, _ = env.reset()
        done = False
        reached_goal = False
        steps = 0
        risks = []
        path_positions = []

        while not done and steps < max_steps:
            svec = build_state_features(env, state)
            action = agent.select_action(svec, epsilon=0.0, valid_actions=env.get_valid_actions())
            state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            reached_goal = terminated
            steps += 1

            pos = np.array([state // env.grid_width, state % env.grid_width], dtype=int)
            path_positions.append((int(pos[0]), int(pos[1])))
            risks.append(env.estimate_combined_discovery_probability(pos))

        if reached_goal:
            success_count += 1

        abab_count = count_abab_oscillation(path_positions)
        if abab_count > 0:
            oscillation_run_count += 1

        step_list.append(steps)
        max_risk_list.append(max(risks) if risks else 0.0)
        avg_risk_list.append(float(np.mean(risks)) if risks else 0.0)
        abab_count_list.append(abab_count)

    env.close()

    return {
        "success_rate": success_count / runs,
        "avg_steps": float(np.mean(step_list)),
        "avg_max_risk": float(np.mean(max_risk_list)),
        "avg_path_risk": float(np.mean(avg_risk_list)),
        "avg_abab_count": float(np.mean(abab_count_list)),
        "oscillation_run_rate": oscillation_run_count / runs,
    }


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate pure DQN on single-sector scenarios")
    parser.add_argument("--model", default="dqn_model.pth")
    parser.add_argument("--scenario-dir", default="config/single_sector_scenarios")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=1200)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.scenario_dir, "*.json")))
    if not files:
        print(f"No scenario files found in: {args.scenario_dir}")
        return

    rows = []
    for path in files:
        m = evaluate_one_scenario(args.model, path, args.runs, args.max_steps)
        rows.append(m)
        print(
            f"{os.path.basename(path)}: "
            f"success={m['success_rate']*100:.1f}% | steps={m['avg_steps']:.1f} | "
            f"max_risk={m['avg_max_risk']:.4f} | path_risk={m['avg_path_risk']:.4f} | "
            f"abab={m['avg_abab_count']:.2f} | osc_run={m['oscillation_run_rate']*100:.1f}%"
        )

    print("\n=== Overall (Single Sector) ===")
    print(f"mean_success_rate: {np.mean([r['success_rate'] for r in rows])*100:.1f}%")
    print(f"mean_avg_steps: {np.mean([r['avg_steps'] for r in rows]):.1f}")
    print(f"mean_avg_max_risk: {np.mean([r['avg_max_risk'] for r in rows]):.4f}")
    print(f"mean_avg_path_risk: {np.mean([r['avg_path_risk'] for r in rows]):.4f}")
    print(f"mean_avg_abab_count: {np.mean([r['avg_abab_count'] for r in rows]):.2f}")
    print(f"mean_oscillation_run_rate: {np.mean([r['oscillation_run_rate'] for r in rows])*100:.1f}%")


if __name__ == "__main__":
    main()
