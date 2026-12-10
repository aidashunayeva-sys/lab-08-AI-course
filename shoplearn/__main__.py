from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Sequence

from shoplearn.checkpoint import CheckpointError
from shoplearn.engine import compare_routes, evaluate_checkpoint, train_session


def non_negative_int(value: str) -> int:
    try:
        iv = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer >= 0, got {value!r}") from exc
    if iv < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {iv}")
    return iv


def positive_int(value: str) -> int:
    try:
        iv = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer >= 1, got {value!r}") from exc
    if iv < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {iv}")
    return iv


def min_two_int(value: str) -> int:
    try:
        iv = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer >= 2, got {value!r}") from exc
    if iv < 2:
        raise argparse.ArgumentTypeError(f"must be >= 2, got {iv}")
    return iv


def alpha_float(value: str) -> float:
    try:
        fv = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float in (0, 1], got {value!r}") from exc
    if math.isnan(fv) or not (0.0 < fv <= 1.0):
        raise argparse.ArgumentTypeError(f"alpha must be in (0, 1], got {value!r}")
    return fv


def half_life_float(value: str) -> float:
    try:
        fv = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float > 0 or inf, got {value!r}") from exc
    if math.isnan(fv) or fv <= 0.0:
        raise argparse.ArgumentTypeError(f"half-life must be > 0 (or inf), got {value!r}")
    return fv


def epsilon_float(value: str) -> float:
    try:
        fv = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float in [0, 1], got {value!r}") from exc
    if math.isnan(fv) or not (0.0 <= fv <= 1.0):
        raise argparse.ArgumentTypeError(f"epsilon must be in [0, 1], got {value!r}")
    return fv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", description="Shop RL CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Train Q-learning agent and save checkpoint")
    p_train.add_argument("--fee", type=non_negative_int, required=True)
    p_train.add_argument("--days", type=positive_int, required=True)
    p_train.add_argument("--seed", type=non_negative_int, required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--alpha", type=alpha_float, default=None)
    p_train.add_argument("--half-life", type=half_life_float, default=None)
    p_train.add_argument("--epsilon", type=epsilon_float, default=None)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint")
    p_eval.add_argument("file", help="Path to checkpoint file")

    p_cmp = subparsers.add_parser("compare", help="Compare sweep, value iteration, and Q-learning")
    p_cmp.add_argument("--fee", type=non_negative_int, required=True)
    p_cmp.add_argument("--days", type=positive_int, required=True)
    p_cmp.add_argument("--n-seeds", type=min_two_int, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            train_session(
                fee=args.fee,
                days=args.days,
                seed=args.seed,
                out_path=args.out,
                resume_path=args.resume,
                alpha=args.alpha,
                half_life=args.half_life,
                epsilon=args.epsilon,
            )
        elif args.command == "evaluate":
            result = evaluate_checkpoint(args.file)
            print(json.dumps(result))
        elif args.command == "compare":
            result = compare_routes(fee=args.fee, days=args.days, n_seeds=args.n_seeds)
            print(json.dumps(result))
    except (CheckpointError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
