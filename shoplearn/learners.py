from __future__ import annotations
import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]."""
    return reward + gamma * np.einsum("ast,t->sa", p_next, v)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """With probability epsilon return a uniformly random legal order, else the best legal order."""
    valid = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(valid))
    return int(valid[np.argmax(q[state, valid])])


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update q[state, action] in place with one Q-learning step."""
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
