# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `q` (11x11 action-value table) | Saved | Stores all accumulated Q-learning updates across previous days; illegal actions are stored as `null` in JSON and restored as `-np.inf`. |
| `visits` (11x11 visit counts) | Saved | Required to compute the exact decaying step size `alpha / (1 + visits[s, a] / half_life)` upon resuming. |
| `state` & `env_state` (`stock`, `day`, demand RNG state) | Saved | Preserves the current shelf inventory, episode day counter (0..99), and NumPy PCG64 bit-generator state so demand draws continue seamlessly. |
| `agent_rng_state` (exploration RNG state) | Saved | Preserves the exact sequence of epsilon-greedy random choices across session boundaries. |
| `days_trained`, `fee`, `seed`, `alpha`, `half_life`, `epsilon` | Saved | Tracks cumulative experience and validates hyperparameter consistency on `--resume`. |
| `legal_mask`, `P`, `R`, `optimum`, `score`, `regret`, `policy`, `q_sha256` | Recomputed | Deterministically derived from `fee` and the current `q` table in milliseconds during `evaluate`. |

Replaying earlier days from `(fee, seed, days)` instead of saving state would defeat the purpose of persistence: every resume would take O(A + B) time instead of O(B), growing slower with each session. Furthermore, replaying relies on exact internal RNG stream reproduction across NumPy versions and cannot continue learning from real-world shop observations where past transitions cannot be re-simulated.

## 2. Tools and storage

- **Checkpoint format:** JSON (`json` standard library) with an explicit `"version": 1` schema and atomic write via a temporary file (`os.replace`). Alternative considered: `pickle` or `.npz`. JSON was chosen because it is human-readable, safe against arbitrary code execution on untrusted files, and directly compatible with `InventoryEnv.get_state()`.
- **Command line library:** `argparse` (standard library). Alternative considered: `click`. `argparse` was chosen to avoid extra third-party runtime dependencies while providing clean subcommands, type validation, and stderr error reporting without tracebacks.
- **Test tool:** `pytest`. Alternative considered: `unittest`. `pytest` was chosen for concise parameterized tests (`@pytest.mark.parametrize`) and built-in `tmp_path` fixtures for isolated checkpoint testing.
- **Dependency pinning:** `requirements.txt` with exact `==` versions and `-e .`. Alternative considered: `uv.lock`. `requirements.txt` works out of the box with standard `pip` in any fresh Python 3.12 virtual environment.
- **CI:** GitHub Actions (`.github/workflows/ci.yml` running `pytest -v` on Python 3.12). Alternative considered: local git pre-commit hooks. GitHub Actions ensures automated verification on every push in a clean Linux environment.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or truncated checkpoint file | Exits with code `1`, prints a short message to `stderr` with no Python traceback, and does not write `--out`. | `test_error_handling_no_traceback_and_no_out_written` |
| Unsupported or missing checkpoint `"version"` | Exits with code `1`, prints a short message to `stderr` with no traceback. | `test_error_handling_no_traceback_and_no_out_written` |
| CLI arguments missing or out of allowed range (`--fee < 0`, `--days < 1`, `--alpha` outside `(0, 1]`, `--epsilon` outside `[0, 1]`, `--n-seeds < 2`) | `argparse` exits with code `2`, prints usage error to `stderr` without a traceback, and does not create `--out`. | `test_error_handling_no_traceback_and_no_out_written` |
| Settings mismatch on `--resume` (`--fee`, `--seed`, `--alpha`, `--half-life`, or `--epsilon`) | Exits with code `1`, prints mismatch details to `stderr` without a traceback, and leaves `--out` untouched. | `test_error_handling_no_traceback_and_no_out_written` |

One failure the program does **not** handle: a hand-edited JSON checkpoint where an illegal action entry in `q` (where `mask[s, a]` is `False`) is replaced by a finite number instead of `null`, or where `visits[s, a] > 0` on an illegal action. Handling this would require validating `np.isneginf(q[~mask]).all()` and `(visits[~mask] == 0).all()` inside `load_checkpoint` against `legal_mask(ShopParams(order_fixed_cost=fee))`.

## 4. AI-use declaration

An AI assistant (Gemini) was used to help structure the `shoplearn` package modules (`checkpoint.py`, `engine.py`, `__main__.py`), draft the `pytest` suite, and configure the GitHub Actions CI workflow. All RL update equations (`bellman_backup`, `epsilon_greedy`, `q_update`) were ported from the author's Lab 07 solution and verified against `lab08_core.py`.
