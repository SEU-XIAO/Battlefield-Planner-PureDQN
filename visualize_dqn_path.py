import argparse
import json
import time

from core.environment import GridEnvironment
from logic.dqn_agent import DQNAgent, STATE_DIM, build_state_features
from scripts_ml.tkinter_renderer import TkinterRenderer


MODEL_PATH = "dqn_model.pth"


def main():
    parser = argparse.ArgumentParser(description="Visualize pure DQN trajectory")
    parser.add_argument("--scenario", default="config/scenario.json", help="scenario json path")
    parser.add_argument("--delay", type=float, default=0.1, help="render delay seconds")
    args = parser.parse_args()

    with open(args.scenario, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    m = scenario["map"]
    renderer = TkinterRenderer(
        width=m["grid_size"],
        height=m["grid_size"],
        start=m["start_pos"],
        goal=m["goal_pos"],
        enemies=scenario.get("enemies", []),
        cell_size=20,
    )

    env = GridEnvironment(args.scenario, render_mode="human", renderer=renderer)
    agent = DQNAgent(state_dim=STATE_DIM, action_dim=env.action_space.n)
    try:
        agent.load(MODEL_PATH)
    except Exception as e:
        env.close()
        raise RuntimeError(
            f"Failed to load model '{MODEL_PATH}'. You may need to retrain after state upgrade (STATE_DIM={STATE_DIM})."
        ) from e

    max_steps = 1500
    state, _ = env.reset()
    done = False
    total_reward = 0.0

    print("开始执行 Pure DQN 轨迹，可关闭窗口结束。")

    while not done and max_steps > 0:
        try:
            if not renderer.root.winfo_exists():
                print("检测到窗口已关闭，结束可视化。")
                break
        except Exception:
            break

        svec = build_state_features(env, state)
        action = agent.select_action(svec, epsilon=0.0, valid_actions=env.get_valid_actions())
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        max_steps -= 1
        time.sleep(args.delay)

    if done:
        print(f"轨迹结束：已到达目标，总回报 {total_reward:.2f}")
    else:
        print(f"轨迹结束：未到达目标，总回报 {total_reward:.2f}")

    print("可视化结束，关闭窗口即可退出。")
    try:
        renderer.root.mainloop()
    except Exception:
        pass
    env.close()


if __name__ == "__main__":
    main()
