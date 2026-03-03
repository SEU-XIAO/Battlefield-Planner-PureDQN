from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


BASE_STATE_DIM = 25
VISIT_HEATMAP_RADIUS = 2
VISIT_HEATMAP_DIM = (2 * VISIT_HEATMAP_RADIUS + 1) ** 2
NEIGHBOR_PROGRESS_DIM = 8
STATE_DIM = BASE_STATE_DIM + VISIT_HEATMAP_DIM + NEIGHBOR_PROGRESS_DIM


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        feat = self.feature(x)
        value = self.value_head(feat)
        adv = self.adv_head(feat)
        return value + (adv - adv.mean(dim=1, keepdim=True))


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        target_update_freq: int = 2000,
        device: str | None = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learn_step = 0

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.online_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = ReplayBuffer()

    def select_action(self, state_vec: np.ndarray, epsilon: float, valid_actions: list[int] | None = None) -> int:
        if valid_actions is None or len(valid_actions) == 0:
            valid_actions = list(range(self.action_dim))

        if random.random() < epsilon:
            return int(random.choice(valid_actions))

        state_t = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_t)

        q_np = q_values.squeeze(0).detach().cpu().numpy()
        masked = np.full_like(q_np, fill_value=-1e9, dtype=np.float32)
        masked[valid_actions] = q_np[valid_actions]
        return int(np.argmax(masked))

    def update(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.online_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            next_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q_target = self.target_net(next_states_t).gather(1, next_actions)
            target = rewards_t + (1.0 - dones_t) * self.gamma * next_q_target

        loss = self.loss_fn(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save(self, path: str):
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            path,
        )

    def load(self, path: str):
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])


def state_to_pos(state: int, grid_width: int) -> np.ndarray:
    return np.array([state // grid_width, state % grid_width], dtype=np.int32)


def build_state_features(env, state: int) -> np.ndarray:
    pos = state_to_pos(state, env.grid_width).astype(np.float32)
    goal = env.goal_pos.astype(np.float32)

    grid_scale = float(max(1, env.grid_width - 1))
    pos_norm = pos / grid_scale
    goal_delta = (goal - pos) / grid_scale

    curr_combined = env.estimate_combined_discovery_probability(pos)
    curr_max = env.estimate_max_discovery_probability(pos)

    neighbor_risks = []
    neighbor_progress = []
    curr_dist = float(np.linalg.norm(pos - goal))
    for action in range(env.action_space.n):
        move = env.actions[action]
        next_pos = pos.astype(np.int32) + move
        if not env._in_bounds(next_pos):
            next_pos = pos.astype(np.int32)
        neighbor_risks.append(env.estimate_combined_discovery_probability(next_pos))
        next_dist = float(np.linalg.norm(next_pos.astype(np.float32) - goal))
        neighbor_progress.append((curr_dist - next_dist) / grid_scale)

    last_move = getattr(env, "last_move", np.array([0, 0], dtype=np.int32)).astype(np.float32)
    move_norm = last_move / grid_scale

    idle_streak = float(getattr(env, "idle_streak", 0))
    idle_feat = np.array([min(idle_streak, 10.0) / 10.0], dtype=np.float32)

    last_action = int(getattr(env, "last_action", -1))
    last_action_onehot = np.zeros(env.action_space.n, dtype=np.float32)
    if 0 <= last_action < env.action_space.n:
        last_action_onehot[last_action] = 1.0

    if hasattr(env, "get_local_visit_heatmap"):
        visit_heatmap = env.get_local_visit_heatmap(pos.astype(np.int32), radius=VISIT_HEATMAP_RADIUS)
    else:
        visit_heatmap = np.zeros(VISIT_HEATMAP_DIM, dtype=np.float32)

    return np.concatenate(
        [
            pos_norm,
            goal_delta,
            np.array([curr_combined, curr_max], dtype=np.float32),
            np.array(neighbor_risks, dtype=np.float32),
            np.array(neighbor_progress, dtype=np.float32),
            move_norm,
            idle_feat,
            last_action_onehot,
            visit_heatmap,
        ]
    ).astype(np.float32)
