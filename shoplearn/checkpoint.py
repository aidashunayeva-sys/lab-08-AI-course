from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """Raised when a checkpoint file is missing, corrupted, or incompatible."""


def _encode_q(q: np.ndarray) -> list[list[float | None]]:
    return [[None if np.isneginf(val) else float(val) for val in row] for row in q]


def _decode_q(raw_q: Any, shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(raw_q, list) or len(raw_q) != shape[0]:
        raise CheckpointError("Invalid Q-table dimensions in checkpoint.")
    q = np.empty(shape, dtype=np.float64)
    for i, row in enumerate(raw_q):
        if not isinstance(row, list) or len(row) != shape[1]:
            raise CheckpointError("Invalid Q-table row in checkpoint.")
        for j, val in enumerate(row):
            if val is None:
                q[i, j] = -np.inf
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                q[i, j] = float(val)
            else:
                raise CheckpointError("Invalid value in Q-table.")
    return q


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(payload)
    serializable["version"] = FORMAT_VERSION
    serializable["q"] = _encode_q(payload["q"])
    serializable["visits"] = payload["visits"].tolist()
    if np.isinf(serializable["half_life"]):
        serializable["half_life"] = "inf"

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    tmp_path.replace(out_path)


def load_checkpoint(path: str | Path, expected_shape: tuple[int, int] = (11, 11)) -> dict[str, Any]:
    cp_path = Path(path)
    if not cp_path.is_file():
        raise CheckpointError(f"Checkpoint file not found: {cp_path}")
    try:
        raw = json.loads(cp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"Failed to read checkpoint JSON: {exc}") from exc

    if not isinstance(raw, dict) or raw.get("version") != FORMAT_VERSION:
        raise CheckpointError("Unsupported or missing checkpoint format version.")

    required_keys = {
        "days_trained", "fee", "seed", "alpha", "half_life",
        "epsilon", "state", "env_state", "agent_rng_state", "q", "visits"
    }
    if not required_keys.issubset(raw.keys()):
        raise CheckpointError("Checkpoint is missing required fields.")

    try:
        q = _decode_q(raw["q"], expected_shape)
        visits = np.asarray(raw["visits"], dtype=np.float64)
        if visits.shape != expected_shape or not np.isfinite(visits).all() or (visits < 0).any():
            raise CheckpointError("Invalid visits table in checkpoint.")

        hl = float("inf") if raw["half_life"] == "inf" else float(raw["half_life"])
        days_trained = int(raw["days_trained"])
        fee = int(raw["fee"])
        seed = int(raw["seed"])
        alpha = float(raw["alpha"])
        epsilon = float(raw["epsilon"])
        state = int(raw["state"])
        if days_trained < 1 or fee < 0 or seed < 0 or not (0.0 < alpha <= 1.0) or not (0.0 <= epsilon <= 1.0) or hl <= 0:
            raise CheckpointError("Corrupted hyperparameters in checkpoint.")

        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = raw["agent_rng_state"]
    except CheckpointError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise CheckpointError(f"Corrupted checkpoint data: {exc}") from exc

    return {
        "days_trained": days_trained,
        "fee": fee,
        "seed": seed,
        "alpha": alpha,
        "half_life": hl,
        "epsilon": epsilon,
        "state": state,
        "env_state": raw["env_state"],
        "agent_rng": agent_rng,
        "q": q,
        "visits": visits,
    }
