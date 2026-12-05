"""Small, reproducible DQN and Double-DQN implementation.

The implementation keeps the algorithmic distinction explicit:

* DQN target: ``max_a Q_target(next_state, a)``
* DDQN target: action selection from online Q, evaluation from target Q

Both agents share the same observation/action interface and training workload.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import random
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .core import ACTIONS, Decision, Observation, OffloadingSimulator, Task
from .strategies import DEFAULT_DECISION_TIME_MS

try:  # Optional at import time so validation can run without PyTorch.
    import torch
    from torch import nn
    from torch.optim import Adam
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    nn = None
    Adam = None


@dataclass
class DQNConfig:
    episodes: int = 160
    tasks_per_episode: int = 48
    replay_capacity: int = 20_000
    batch_size: int = 64
    warmup_steps: int = 500
    gamma: float = 0.98
    learning_rate: float = 5e-4
    target_update_interval: int = 250
    train_interval: int = 1
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 7_000
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 20261128
    device: str = "auto"


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.data: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []

    def append(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        item = (state.copy(), int(action), float(reward), next_state.copy(), bool(done))
        if len(self.data) >= self.capacity:
            self.data.pop(0)
        self.data.append(item)

    def sample(self, batch_size: int) -> list[tuple[np.ndarray, int, float, np.ndarray, bool]]:
        return self.rng.sample(self.data, batch_size)

    def __len__(self) -> int:
        return len(self.data)


if nn is not None:

    class QNetwork(nn.Module):
        def __init__(self, input_dim: int, hidden_sizes: Iterable[int], action_dim: int) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            previous = input_dim
            for width in hidden_sizes:
                layers.extend([nn.Linear(previous, width), nn.ReLU()])
                previous = width
            layers.append(nn.Linear(previous, action_dim))
            self.model = nn.Sequential(*layers)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.model(x)

else:

    class QNetwork:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch is required for DQN/DDQN; install requirements.txt")


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Run `python -m pip install -r requirements.txt` "
            "or install the training extra."
        )


def _device(config: DQNConfig):
    _require_torch()
    if config.device != "auto":
        return torch.device(config.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DQNAgent:
    def __init__(
        self,
        observation_dim: int,
        config: Optional[DQNConfig] = None,
        double: bool = False,
        name: Optional[str] = None,
    ) -> None:
        _require_torch()
        self.config = config or DQNConfig()
        self.double = double
        self.name = name or ("ddqn" if double else "dqn")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.device = _device(self.config)
        self.observation_dim = observation_dim
        self.action_dim = len(ACTIONS)
        self.online = QNetwork(observation_dim, self.config.hidden_sizes, self.action_dim).to(self.device)
        self.target = QNetwork(observation_dim, self.config.hidden_sizes, self.action_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = Adam(self.online.parameters(), lr=self.config.learning_rate)
        self.replay = ReplayBuffer(self.config.replay_capacity, self.config.seed)
        self.total_steps = 0
        self.gradient_steps = 0

    def epsilon(self, step: Optional[int] = None) -> float:
        step_value = self.total_steps if step is None else step
        fraction = min(1.0, step_value / max(1, self.config.epsilon_decay_steps))
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    def action_index(self, observation: Observation, explore: bool = False) -> int:
        state = observation.vector()
        if explore and random.random() < self.epsilon():
            return random.randrange(self.action_dim)
        with torch.no_grad():
            tensor = torch.from_numpy(state).to(self.device).unsqueeze(0)
            return int(self.online(tensor).argmax(dim=1).item())

    def choose(self, observation: Observation, explore: bool = False) -> Decision:
        action_index = self.action_index(observation, explore=explore)
        decision_time = DEFAULT_DECISION_TIME_MS[self.name]
        return Decision(ACTIONS[action_index], decision_time, f"{self.name}_q_policy")

    def observe(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> Optional[float]:
        self.replay.append(state, action, reward, next_state, done)
        self.total_steps += 1
        if self.total_steps % max(1, self.config.train_interval) != 0:
            return None
        if len(self.replay) < max(self.config.batch_size, self.config.warmup_steps):
            return None
        loss = self.train_step()
        if self.total_steps % max(1, self.config.target_update_interval) == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss

    def train_step(self) -> float:
        batch = self.replay.sample(self.config.batch_size)
        states = torch.from_numpy(np.stack([item[0] for item in batch])).to(self.device)
        actions = torch.tensor([item[1] for item in batch], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor([item[2] for item in batch], dtype=torch.float32, device=self.device)
        next_states = torch.from_numpy(np.stack([item[3] for item in batch])).to(self.device)
        dones = torch.tensor([item[4] for item in batch], dtype=torch.float32, device=self.device)
        q_values = self.online(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            if self.double:
                next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
                next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_values = self.target(next_states).max(dim=1).values
            target = rewards + self.config.gamma * (1.0 - dones) * next_values
        loss = nn.functional.smooth_l1_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.gradient_steps += 1
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        _require_torch()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": self.name,
                "double": self.double,
                "observation_dim": self.observation_dim,
                "config": asdict(self.config),
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
            },
            target,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> DQNAgent:
        _require_torch()
        payload = torch.load(path, map_location="cpu")
        config_data = dict(payload["config"])
        config_data["hidden_sizes"] = tuple(config_data["hidden_sizes"])
        config_data["device"] = device
        agent = cls(
            int(payload["observation_dim"]),
            DQNConfig(**config_data),
            double=bool(payload["double"]),
            name=str(payload["name"]),
        )
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        agent.online.eval()
        agent.target.eval()
        return agent


class FrozenRLStrategy:
    """Adapter that exposes a trained agent as a normal strategy."""

    def __init__(self, agent: DQNAgent) -> None:
        self.agent = agent
        self.name = agent.name

    def choose(self, observation: Observation) -> Decision:
        return self.agent.choose(observation, explore=False)

    def reset(self) -> None:
        return None


def train_agent(
    algorithm: str,
    simulator_factory,
    workload_factory,
    observation_dim: int,
    config: Optional[DQNConfig] = None,
    checkpoint_path: Optional[str | Path] = None,
) -> tuple[DQNAgent, list[float]]:
    """Train a DQN or DDQN on the supplied train-only factories."""
    _require_torch()
    cfg = config or DQNConfig()
    algorithm = algorithm.lower()
    if algorithm not in {"dqn", "ddqn"}:
        raise ValueError("algorithm must be dqn or ddqn")
    agent = DQNAgent(observation_dim, cfg, double=algorithm == "ddqn", name=algorithm)
    episode_rewards: list[float] = []
    for episode in range(cfg.episodes):
        simulator: OffloadingSimulator = simulator_factory(episode)
        tasks: list[Task] = workload_factory(episode, cfg.tasks_per_episode)
        simulator.reset()
        total_reward = 0.0
        for index, task in enumerate(tasks):
            observation = simulator.observe(task)
            state = observation.vector()
            action_index = agent.action_index(observation, explore=True)
            decision = Decision(ACTIONS[action_index], DEFAULT_DECISION_TIME_MS[algorithm], f"{algorithm}_train")
            outcome = simulator.apply(task, decision)
            total_reward += outcome.reward
            if index + 1 < len(tasks):
                next_state = simulator.observe(tasks[index + 1]).vector()
            else:
                next_state = np.zeros_like(state)
            agent.observe(state, action_index, outcome.reward, next_state, index + 1 == len(tasks))
        episode_rewards.append(total_reward / max(1, len(tasks)))
    if checkpoint_path:
        agent.save(checkpoint_path)
    return agent, episode_rewards

