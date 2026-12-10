import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    run_q_learning,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        capture_output=True,
        text=True,
    )


def test_lab07_self_checks() -> None:
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_matches_reference_run_q_learning(tmp_path: Path) -> None:
    ckpt = tmp_path / "ref.json"
    res = run_cli("train", "--fee", "200", "--days", "350", "--seed", "7", "--out", str(ckpt))
    assert res.returncode == 0, res.stderr

    eval_res = run_cli("evaluate", str(ckpt))
    assert eval_res.returncode == 0, eval_res.stderr
    data = json.loads(eval_res.stdout)

    params = ShopParams(order_fixed_cost=200)
    ref = run_q_learning(params, 0.95, 350, 7, epsilon_greedy, q_update)
    assert np.isclose(data["score"], ref.score)
    assert data["policy"] == [int(x) for x in ref.policy.probs.argmax(axis=1)]


@pytest.mark.parametrize("days_a,days_b,half_life", [(120, 230, "50"), (75, 125, "inf")])
def test_resume_bit_exact_equality(tmp_path: Path, days_a: int, days_b: int, half_life: str) -> None:
    one_shot = tmp_path / "one_shot.json"
    resumed = tmp_path / "resumed.json"

    r1 = run_cli(
        "train", "--fee", "200", "--days", str(days_a + days_b), "--seed", "42",
        "--half-life", half_life, "--out", str(one_shot)
    )
    assert r1.returncode == 0

    r2a = run_cli(
        "train", "--fee", "200", "--days", str(days_a), "--seed", "42",
        "--half-life", half_life, "--out", str(resumed)
    )
    assert r2a.returncode == 0

    r2b = run_cli(
        "train", "--fee", "200", "--days", str(days_b), "--seed", "42",
        "--resume", str(resumed), "--out", str(resumed)
    )
    assert r2b.returncode == 0

    ev_one = json.loads(run_cli("evaluate", str(one_shot)).stdout)
    ev_res = json.loads(run_cli("evaluate", str(resumed)).stdout)

    assert ev_res["days_trained"] == days_a + days_b
    assert ev_res["q_sha256"] == ev_one["q_sha256"]
    assert ev_res["policy"] == ev_one["policy"]
    assert ev_res["score"] == ev_one["score"]


def test_compare_output_schema() -> None:
    res = run_cli("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["fee"] == 200
    assert data["days"] == 500
    assert data["n_seeds"] == 2
    assert isinstance(data["optimum"], float)
    routes = {r["route"] for r in data["routes"]}
    assert routes == {"order-up-to sweep", "value iteration", "Q-learning"}


def test_error_handling_no_traceback_and_no_out_written(tmp_path: Path) -> None:
    valid_ckpt = tmp_path / "valid.json"
    assert run_cli("train", "--fee", "100", "--days", "50", "--seed", "1", "--out", str(valid_ckpt)).returncode == 0

    bad_out = tmp_path / "should_not_exist.json"
    r_missing = run_cli("train", "--fee", "100", "--days", "50", "--seed", "1", "--resume", str(tmp_path / "nope.json"), "--out", str(bad_out))
    assert r_missing.returncode != 0
    assert "Traceback" not in r_missing.stderr
    assert not bad_out.exists()

    trunc = tmp_path / "trunc.json"
    trunc.write_text(valid_ckpt.read_text()[:40], encoding="utf-8")
    r_trunc = run_cli("evaluate", str(trunc))
    assert r_trunc.returncode != 0
    assert "Traceback" not in r_trunc.stderr

    wrong_ver = tmp_path / "wrong_ver.json"
    payload = json.loads(valid_ckpt.read_text())
    payload["version"] = 999
    wrong_ver.write_text(json.dumps(payload), encoding="utf-8")
    r_ver = run_cli("evaluate", str(wrong_ver))
    assert r_ver.returncode != 0
    assert "Traceback" not in r_ver.stderr

    for bad_args in [
        ("train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", str(bad_out)),
        ("train", "--fee", "0", "--days", "0", "--seed", "0", "--out", str(bad_out)),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "0", "--out", str(bad_out)),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--epsilon", "1.5", "--out", str(bad_out)),
        ("compare", "--fee", "0", "--days", "100", "--n-seeds", "1"),
    ]:
        r_arg = run_cli(*bad_args)
        assert r_arg.returncode != 0
        assert "Traceback" not in r_arg.stderr
        assert not bad_out.exists()

    for mismatch_args in [
        ("--fee", "200", "--seed", "1"),
        ("--fee", "100", "--seed", "2"),
        ("--fee", "100", "--seed", "1", "--alpha", "0.1"),
    ]:
        r_mis = run_cli("train", *mismatch_args, "--days", "10", "--resume", str(valid_ckpt), "--out", str(bad_out))
        assert r_mis.returncode != 0
        assert "Traceback" not in r_mis.stderr
        assert not bad_out.exists()
