import json
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.physics import DetectionPhysics


class GridEnvironment(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, scenario_path: str, render_mode: str = "ansi", renderer=None):
        super().__init__()
        with open(scenario_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        m = cfg["map"]
        self.grid_width = int(m["grid_size"])
        self.grid_height = int(m["grid_size"])
        self.start_pos = np.array(m["start_pos"], dtype=int)
        self.goal_pos = np.array(m["goal_pos"], dtype=int)
        self.enemies = cfg.get("enemies", [])
        self.obstacles = []

        self.physics = DetectionPhysics()
        self.agent_pos = None
        self.recent_positions = deque(maxlen=10)
        self.visit_counts = np.zeros((self.grid_height, self.grid_width), dtype=np.float32)
        self.last_action = -1
        self.last_move = np.array([0, 0], dtype=int)
        self.idle_streak = 0
        self.stall_steps = 0
        self.max_stall_steps = int(max(60, 2 * self.grid_width))
        self.episode_step = 0
        self.escape_phase_steps = int(max(20, self.grid_width // 2))
        self.escape_target_dist = float(max(4.0, self.grid_width * 0.2))
        self.best_goal_dist = float("inf")
        self.no_progress_steps = 0
        self.render_mode = render_mode
        self.renderer = renderer

        self.action_space = spaces.Discrete(8)
        self.observation_space = spaces.Discrete(self.grid_width * self.grid_height)
        self.actions = {
            0: np.array([-1, 0], dtype=int),
            1: np.array([1, 0], dtype=int),
            2: np.array([0, -1], dtype=int),
            3: np.array([0, 1], dtype=int),
            4: np.array([-1, -1], dtype=int),
            5: np.array([-1, 1], dtype=int),
            6: np.array([1, -1], dtype=int),
            7: np.array([1, 1], dtype=int),
        }

    def _pos_to_state(self, pos: np.ndarray) -> int:
        return int(pos[0] * self.grid_width + pos[1])

    def _in_bounds(self, pos: np.ndarray) -> bool:
        return 0 <= pos[0] < self.grid_height and 0 <= pos[1] < self.grid_width

    def get_valid_actions(self, pos: np.ndarray | None = None) -> list[int]:
        if pos is None:
            if self.agent_pos is None:
                return list(range(self.action_space.n))
            pos = self.agent_pos

        valid_actions = []
        for action, move in self.actions.items():
            next_pos = pos + move
            if self._in_bounds(next_pos):
                valid_actions.append(int(action))
        return valid_actions

    def estimate_max_discovery_probability(self, pos: np.ndarray) -> float:
        p_max = 0.0
        point = np.array([int(pos[0]), int(pos[1])], dtype=np.float32)
        for enemy in self.enemies:
            p = self.physics.compute_discovery_probability(point, enemy)
            if p > p_max:
                p_max = p
        return float(p_max)

    def estimate_combined_discovery_probability(self, pos: np.ndarray) -> float:
        point = np.array([int(pos[0]), int(pos[1])], dtype=np.float32)
        p_not = 1.0
        for enemy in self.enemies:
            p = self.physics.compute_discovery_probability(point, enemy)
            p_not *= (1.0 - p)
        return float(1.0 - p_not)

    def get_local_visit_heatmap(self, pos: np.ndarray, radius: int = 2) -> np.ndarray:
        size = 2 * int(radius) + 1
        patch = np.zeros((size, size), dtype=np.float32)
        cx, cy = int(pos[0]), int(pos[1])

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr = cx + dr
                cc = cy + dc
                if 0 <= rr < self.grid_height and 0 <= cc < self.grid_width:
                    patch[dr + radius, dc + radius] = self.visit_counts[rr, cc]

        peak = float(np.max(self.visit_counts))
        if peak > 0.0:
            patch = np.log1p(patch) / np.log1p(peak)
        return patch.reshape(-1)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        self.recent_positions.clear()
        self.recent_positions.append((int(self.agent_pos[0]), int(self.agent_pos[1])))
        self.visit_counts.fill(0.0)
        self.visit_counts[int(self.agent_pos[0]), int(self.agent_pos[1])] = 1.0
        self.last_action = -1
        self.last_move = np.array([0, 0], dtype=int)
        self.idle_streak = 0
        self.stall_steps = 0
        self.episode_step = 0
        self.best_goal_dist = float(np.linalg.norm(self.agent_pos - self.goal_pos))
        self.no_progress_steps = 0
        if self.render_mode == "human" and self.renderer is not None:
            self.renderer.render(self.agent_pos)
        return self._pos_to_state(self.agent_pos), {}

    def step(self, action: int):
        self.episode_step += 1
        move = self.actions[int(action)]
        next_pos = self.agent_pos + move
        progress = 0.0
        p_comb = 1.0
        p_max = 1.0

        if not self._in_bounds(next_pos):
            next_pos = self.agent_pos
            reward = -4.0
        else:
            curr_dist = float(np.linalg.norm(self.agent_pos - self.goal_pos))
            next_dist = float(np.linalg.norm(next_pos - self.goal_pos))
            progress = curr_dist - next_dist

            p_comb = self.estimate_combined_discovery_probability(next_pos)
            p_max = self.estimate_max_discovery_probability(next_pos)

            risk_w_comb = 8.0
            risk_w_max = 6.0
            curr_start_dist = float(np.linalg.norm(self.agent_pos - self.start_pos))
            if self.episode_step <= self.escape_phase_steps and curr_start_dist < self.escape_target_dist:
                risk_w_comb = 6.0
                risk_w_max = 4.5

            reward = -1.0
            reward += 0.8 * progress
            reward -= (risk_w_comb * p_comb + risk_w_max * p_max)

            if self.episode_step <= self.escape_phase_steps:
                next_start_dist = float(np.linalg.norm(next_pos - self.start_pos))
                escape_progress = next_start_dist - curr_start_dist
                reward += 1.0 * escape_progress
                if curr_start_dist < 2.0 and escape_progress <= 0.0:
                    reward -= 0.8

            is_safe_zone = p_comb <= 0.05 and p_max <= 0.05
            if is_safe_zone:
                reward += 1.0 * progress
                if progress <= 0.0:
                    reward -= 0.4

            if p_comb >= 0.5:
                reward -= 4.0
            if p_comb >= 0.8:
                reward -= 8.0

            if int(next_pos[0]) == int(self.agent_pos[0]) and int(next_pos[1]) == int(self.agent_pos[1]):
                reward -= 1.5

            if np.array_equal(next_pos, self.goal_pos):
                reward += 120.0

            if not np.array_equal(next_pos, self.goal_pos):
                next_key = (int(next_pos[0]), int(next_pos[1]))
                revisit_count = sum(1 for p in self.recent_positions if p == next_key)
                if revisit_count >= 1:
                    reward -= min(1.5, 0.5 * revisit_count)

                if len(self.recent_positions) >= 2 and next_key == self.recent_positions[-2]:
                    reward -= 1.2

        if not np.array_equal(next_pos, self.goal_pos):
            next_goal_dist = float(np.linalg.norm(next_pos - self.goal_pos))
            if next_goal_dist + 1e-6 < self.best_goal_dist:
                self.best_goal_dist = next_goal_dist
                self.no_progress_steps = 0
            else:
                self.no_progress_steps += 1
                if p_comb <= 0.2:
                    reward -= min(1.2, 0.01 * self.no_progress_steps)

        prev_pos = self.agent_pos.copy()
        self.agent_pos = next_pos
        self.visit_counts[int(self.agent_pos[0]), int(self.agent_pos[1])] += 1.0
        self.last_action = int(action)
        self.last_move = (self.agent_pos - prev_pos).astype(int)
        if int(self.last_move[0]) == 0 and int(self.last_move[1]) == 0:
            self.idle_streak += 1
        else:
            self.idle_streak = 0

        if np.array_equal(self.agent_pos, self.goal_pos):
            self.stall_steps = 0
        elif progress > 0.05:
            self.stall_steps = 0
        else:
            self.stall_steps += 1

        if len(self.recent_positions) >= 2:
            prev2 = self.recent_positions[-2]
            if (int(self.agent_pos[0]), int(self.agent_pos[1])) == prev2:
                self.stall_steps += 1

        self.recent_positions.append((int(self.agent_pos[0]), int(self.agent_pos[1])))
        terminated = bool(np.array_equal(self.agent_pos, self.goal_pos))
        truncated = bool((not terminated) and self.stall_steps >= self.max_stall_steps)

        if self.render_mode == "human" and self.renderer is not None:
            self.renderer.render(self.agent_pos)

        return self._pos_to_state(self.agent_pos), float(reward), terminated, truncated, {}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
