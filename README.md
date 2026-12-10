# shoplearn — Resumable Q-Learning for Inventory Management

Command-line RL package (`shoplearn`) for tabular Q-learning, value iteration, and order-up-to policy evaluation (`lab08_core.py`).

## Setup (Python 3.12)

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run Tests

    pytest -v

## Usage

Train for 3,000 days and save checkpoint:

    python -m shoplearn train --fee 200 --days 3000 --seed 0 --out checkpoint.json

Resume training for 7,000 more days:

    python -m shoplearn train --fee 200 --days 7000 --seed 0 --resume checkpoint.json --out checkpoint.json

Evaluate checkpoint:

    python -m shoplearn evaluate checkpoint.json

Compare strategies across seeds:

    python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
