from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from env_macro import mp_rule
from params import Params

STATE_KEYS = ("obs_0", "obs_1", "obs_2", "obs_3", "obs_4")
ACTION_KEYS = ("act_0", "act_1", "act_2")

DEFAULT_ROLLOUT_PATH = Path("rollouts/rollout.csv")
DEFAULT_TAIL_N = 50
DEFAULT_TOL = 1e-4


def _is_truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)

    text = str(value).strip()
    if not text:
        return False
    try:
        return bool(float(text))
    except ValueError:
        return text.lower() in {"true", "yes", "y"}


def sanitize_rollout_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if rows and _is_truthy(rows[-1].get("info_TimeLimit.truncated")):
        return rows[:-1]
    return list(rows)


def load_rollout_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _rows_to_array(rows: List[Dict[str, object]], keys: tuple[str, ...]) -> np.ndarray:
    return np.asarray([[float(row[key]) for key in keys] for row in rows], dtype=np.float64)


def compute_candidate_eq(
    rows: List[Dict[str, object]],
    params: Params,
    tail_n: int = DEFAULT_TAIL_N,
    tol: float = DEFAULT_TOL,
) -> Dict[str, float | bool | int]:
    if tail_n <= 0:
        raise ValueError(f"tail_n must be positive, got {tail_n}.")

    valid_rows = sanitize_rollout_rows(rows)
    if not valid_rows:
        raise ValueError("No valid rollout rows available for candidate-equilibrium diagnostics.")

    tail_rows = valid_rows[-tail_n:]
    state_arr = _rows_to_array(tail_rows, STATE_KEYS)
    action_arr = _rows_to_array(tail_rows, ACTION_KEYS)

    state_mean = state_arr.mean(axis=0)
    action_mean = action_arr.mean(axis=0)

    m_path = state_arr[:, 0]

    money_step_diffs = np.diff(m_path)
    money_net_change = float(m_path[-1] - m_path[0])
    if money_step_diffs.size > 0:
        money_mean_step_change = float(money_step_diffs.mean())
        money_max_step_change = float(money_step_diffs.max())
    else:
        money_mean_step_change = 0.0
        money_max_step_change = 0.0

    state_band_max = float(np.abs(state_arr - state_mean).max())

    state_band_max_no_money = float(np.abs(state_arr[:, 1:] - state_mean[1:]).max())

    m_bar, b_bar, pi_bar, c_bar, h_bar = state_mean
    c_act_bar, b_act_bar, h_act_bar = action_mean
    r_hat = 1.0 + mp_rule(float(pi_bar), params)

    fisher_euler_residual = float(r_hat - pi_bar / params.beta)
    money_demand_residual = float(
        m_bar - c_bar * ((r_hat - 1.0) / (params.chi * r_hat)) ** (-1.0 / params.sigma)
    )
    labour_supply_residual = float(1.0 - c_bar**params.sigma * h_bar**params.phi)
    output_residual = float(c_bar - 1.0)

    if len(tail_rows) <= 1:
        state_band_max = 1e10
        state_band_max_no_money = 1e10

    return {
        "is_full_ce": bool(state_band_max <= tol),
        "is_partial_ce": bool(state_band_max_no_money <= tol),
        "is_ce_band": bool(state_band_max <= tol),
        "tail_n_used": int(len(tail_rows)),
        "tol": float(tol),
        "state_band_max": state_band_max,
        "state_band_max_no_money": state_band_max_no_money,
        "money_net_change": money_net_change,
        "money_mean_step_change": money_mean_step_change,
        "money_max_step_change": money_max_step_change,
        "m": float(m_bar),
        "b": float(b_bar),
        "pi": float(pi_bar),
        "c": float(c_bar),
        "h": float(h_bar),
        "c_act": float(c_act_bar),
        "b_act": float(b_act_bar),
        "h_act": float(h_act_bar),
        "R": float(r_hat),
        "fisher_euler_residual": fisher_euler_residual,
        "money_demand_residual": money_demand_residual,
        "labour_supply_residual": labour_supply_residual,
        "output_residual": output_residual,
    }


def format_candidate_eq(result: Dict[str, float | bool | int]) -> str:
    full_flag = "yes" if result["is_full_ce"] else "no"
    partial_flag = "yes" if result["is_partial_ce"] else "no"
    return (
        f"full_state_stationary={full_flag} "
        f"partial_state_stationary={partial_flag} "
        f"band_stationary={result['is_ce_band']} "
        f"tail_n={int(result['tail_n_used'])} "
        f"tol={float(result['tol']):.1e} "
        f"m={float(result['m']):.6g} "
        f"b={float(result['b']):.6g} "
        f"pi={float(result['pi']):.6g} "
        f"c={float(result['c']):.6g} "
        f"h={float(result['h']):.6g} "
        f"c_act={float(result['c_act']):.6g} "
        f"b_act={float(result['b_act']):.6g} "
        f"h_act={float(result['h_act']):.6g} "
        f"R={float(result['R']):.6g} "
        f"state_band_max={float(result['state_band_max']):.6g} "
        f"state_band_max_no_money={float(result['state_band_max_no_money']):.6g} "
        f"money_net_change={float(result['money_net_change']):.6g} "
        f"money_mean_step_change={float(result['money_mean_step_change']):.6g} "
        f"money_max_step_change={float(result['money_max_step_change']):.6g} "
        f"fisher_euler={float(result['fisher_euler_residual']):.6g} "
        f"money_demand={float(result['money_demand_residual']):.6g} "
        f"labour_supply={float(result['labour_supply_residual']):.6g} "
        f"output={float(result['output_residual']):.6g}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute candidate-equilibrium diagnostics for a rollout.")
    parser.add_argument("--rollout", type=Path, default=DEFAULT_ROLLOUT_PATH)
    parser.add_argument("--tail-n", type=int, default=DEFAULT_TAIL_N)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rollout_rows(args.rollout)
    result = compute_candidate_eq(rows, Params.default(), tail_n=args.tail_n, tol=args.tol)
    print(format_candidate_eq(result))


if __name__ == "__main__":
    main()
