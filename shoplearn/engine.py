from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


def train_session(
    fee: int,
    days: int,
    seed: int,
    out_path: str | Path,
    resume_path: str | Path | None = None,
    alpha: float | None = None,
    half_life: float | None = None,
    epsilon: float | None = None,
) -> None:
    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)
    env = InventoryEnv(params)

    if resume_path is None:
        eff_alpha = 0.5 if alpha is None else alpha
        eff_half_life = 50.0 if half_life is None else half_life
        eff_epsilon = 0.2 if epsilon is None else epsilon

        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        q = np.zeros(mask.shape, dtype=np.float64)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.float64)
        state, _ = env.reset(seed=env_seed)
        days_trained = 0
    else:
        ckpt = load_checkpoint(resume_path, expected_shape=mask.shape)
        if ckpt["fee"] != fee:
            raise CheckpointError(f"Fee mismatch: CLI gave {fee}, checkpoint has {ckpt['fee']}.")
        if ckpt["seed"] != seed:
            raise CheckpointError(f"Seed mismatch: CLI gave {seed}, checkpoint has {ckpt['seed']}.")
        if alpha is not None and not np.isclose(alpha, ckpt["alpha"], rtol=0.0, atol=1e-12):
            raise CheckpointError(f"Alpha mismatch: CLI gave {alpha}, checkpoint has {ckpt['alpha']}.")
        if half_life is not None:
            if not (np.isinf(half_life) and np.isinf(ckpt["half_life"])) and not np.isclose(
                half_life, ckpt["half_life"], rtol=0.0, atol=1e-12
            ):
                raise CheckpointError(f"Half-life mismatch: CLI gave {half_life}, checkpoint has {ckpt['half_life']}.")
        if epsilon is not None and not np.isclose(epsilon, ckpt["epsilon"], rtol=0.0, atol=1e-12):
            raise CheckpointError(f"Epsilon mismatch: CLI gave {epsilon}, checkpoint has {ckpt['epsilon']}.")

        try:
            env.set_state(ckpt["env_state"])
        except ValueError as exc:
            raise CheckpointError(f"Invalid environment state in checkpoint: {exc}") from exc

        eff_alpha = ckpt["alpha"]
        eff_half_life = ckpt["half_life"]
        eff_epsilon = ckpt["epsilon"]
        agent_rng = ckpt["agent_rng"]
        q = ckpt["q"]
        visits = ckpt["visits"]
        state = ckpt["state"]
        days_trained = ckpt["days_trained"]

        if not (0 <= state <= params.capacity):
            raise CheckpointError(f"Corrupted stock state {state} in checkpoint.")

    for _ in range(days):
        action = int(epsilon_greedy(q, state, eff_epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = eff_alpha / (1.0 + visits[state, action] / eff_half_life)
        visits[state, action] += 1.0
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    save_checkpoint(
        out_path,
        {
            "days_trained": days_trained + days,
            "fee": fee,
            "seed": seed,
            "alpha": eff_alpha,
            "half_life": eff_half_life,
            "epsilon": eff_epsilon,
            "state": state,
            "env_state": env.get_state(),
            "agent_rng_state": agent_rng.bit_generator.state,
            "q": q,
            "visits": visits,
        },
    )


def evaluate_checkpoint(path: str | Path) -> dict[str, Any]:
    ckpt = load_checkpoint(path)
    params = ShopParams(order_fixed_cost=ckpt["fee"])
    mask = legal_mask(params)
    q = ckpt["q"].copy()
    q[~mask] = -np.inf

    policy = greedy_policy(q, mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    vi = run_value_iteration(params, GAMMA, bellman_backup)
    optimum = vi.score
    regret = optimum - score
    policy_list = [int(x) for x in policy.probs.argmax(axis=1)]
    q_bytes = np.ascontiguousarray(q, dtype="<f8").tobytes()
    q_sha256 = hashlib.sha256(q_bytes).hexdigest()

    return {
        "days_trained": ckpt["days_trained"],
        "fee": ckpt["fee"],
        "seed": ckpt["seed"],
        "score": score,
        "optimum": optimum,
        "regret": regret,
        "policy": policy_list,
        "q_sha256": q_sha256,
    }


def compare_routes(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    params = ShopParams(order_fixed_cost=fee)
    seeds = tuple(range(n_seeds))
    cmp = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=seeds,
    )
    return {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": cmp.optimum,
        "routes": cmp.rows(),
    }
