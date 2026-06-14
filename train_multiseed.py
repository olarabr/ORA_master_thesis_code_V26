from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str((Path("runs") / ".mplconfig").resolve()))

import matplotlib
import numpy as np

import train

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def format_lambda(value: float) -> str:
    return f"{float(value):g}"


def lambda_slug(value: float) -> str:
    text = format_lambda(value).replace("-", "neg_").replace(".", "p")
    return f"lambda_{text}"


def default_output_paths() -> tuple[Path, Path, Path, Path]:
    params = train.Params.default()
    if params.USE_INFLATION_TARGETING:
        experiment_root = Path("inflation_target") / lambda_slug(params.lambda_inflation)
        out_runs = Path("runs") / experiment_root
        out_models = Path("models") / experiment_root
    else:
        out_runs = Path("runs") / "multiseed"
        out_models = Path("models") / "multiseed"

    return (
        out_runs,
        out_models,
        out_runs / "eval_mean_ci.png",
        out_runs / "eval_mean_ci.csv",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAC training for multiple seeds and plot CI.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16],
        help="List of seeds, e.g. --seeds 1 2 3 4 5",
    )
    parser.add_argument("--timesteps", type=int, default=train.TOTAL_TIMESTEPS)
    parser.add_argument(
        "--out-runs",
        type=Path,
        default=None,
        help=(
            "Output root for per-seed run logs. Defaults to "
            "runs/inflation_target/lambda_<value> when USE_INFLATION_TARGETING=True, "
            "otherwise runs/multiseed."
        ),
    )
    parser.add_argument(
        "--out-models",
        type=Path,
        default=None,
        help=(
            "Output root for per-seed models. Defaults to "
            "models/inflation_target/lambda_<value> when USE_INFLATION_TARGETING=True, "
            "otherwise models/multiseed."
        ),
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        default=None,
        help="Output path for the aggregate CI plot. Defaults to <out-runs>/eval_mean_ci.png.",
    )
    parser.add_argument(
        "--csv-file",
        type=Path,
        default=None,
        help="Output path for the aggregate CI CSV. Defaults to <out-runs>/eval_mean_ci.csv.",
    )
    parser.add_argument("--n-envs", type=int, default=train.N_ENVS)
    parser.add_argument(
        "--n-burn",
        type=int,
        default=train.N_BURN,
        help="Initial random-action burn-in steps before normal SAC exploration/training.",
    )
    parser.add_argument("--eval-freq", type=int, default=train.EVAL_FREQ)
    parser.add_argument("--n-eval-episodes", type=int, default=train.N_EVAL_EPISODES)
    parser.add_argument("--use-vecnormalize", action="store_true", default=train.USE_VECNORMALIZE)
    parser.add_argument("--tail-window", type=int, default=50, help="Tail window used in discounted reward metric")
    return parser.parse_args()


def resolve_output_paths(args: argparse.Namespace) -> None:
    default_out_runs, default_out_models, default_plot_file, default_csv_file = default_output_paths()

    args.out_runs = args.out_runs or default_out_runs
    args.out_models = args.out_models or default_out_models
    args.plot_file = args.plot_file or (
        args.out_runs / default_plot_file.name if args.out_runs != default_out_runs else default_plot_file
    )
    args.csv_file = args.csv_file or (
        args.out_runs / default_csv_file.name if args.out_runs != default_out_runs else default_csv_file
    )


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def clean_outputs(
    *,
    seeds: Sequence[int],
    out_runs: Path,
    out_models: Path,
    plot_file: Path,
    csv_file: Path,
) -> None:
    targets = [out_runs / f"seed_{seed}" for seed in seeds]
    targets += [out_models / f"seed_{seed}" for seed in seeds]
    targets += [plot_file, csv_file]

    for target in targets:
        if target.exists():
            print(f"[multiseed] Removing stale artifact: {target}")
            remove_path(target)


def load_discounted_tail_curve(csv_path: Path, tail_window: int) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding=None)
    if arr.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    metric_name = f"mean_discounted_reward_tail{tail_window}"
    timesteps = np.atleast_1d(arr["timesteps"]).astype(np.int64)
    metric = np.atleast_1d(arr[metric_name]).astype(np.float64)
    return timesteps, metric


def build_eval_timestep_grid(total_timesteps: int, eval_freq: int, n_envs: int) -> np.ndarray:
    eval_step = eval_freq * n_envs
    if eval_step <= 0:
        raise ValueError(
            f"eval_freq * n_envs must be positive, got eval_freq={eval_freq}, n_envs={n_envs}."
        )
    return np.arange(eval_step, total_timesteps + 1, eval_step, dtype=np.int64)


def align_curves_to_grid(
    curves: Sequence[Tuple[np.ndarray, np.ndarray]],
    timestep_grid: np.ndarray,
) -> np.ndarray:
    aligned_rewards: List[np.ndarray] = []
    for ts, rewards in curves:
        aligned = np.full_like(timestep_grid, np.nan, dtype=np.float64)
        if ts.size > 0:
            idx = np.searchsorted(timestep_grid, ts)
            valid = (idx < timestep_grid.size) & (timestep_grid[idx] == ts)
            aligned[idx[valid]] = rewards[valid]
        aligned_rewards.append(aligned)
    return np.vstack(aligned_rewards)


def write_summary_csv(csv_path: Path, timesteps: np.ndarray, mean: np.ndarray, ci95: np.ndarray, metric_label: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timesteps", metric_label, "ci95_low", "ci95_high"])
        for t, m, c in zip(timesteps, mean, ci95):
            writer.writerow([int(t), float(m), float(m - c), float(m + c)])


def plot_ci(
    plot_path: Path,
    timesteps: np.ndarray,
    mean: np.ndarray,
    ci95: np.ndarray,
    n_seeds: int,
    metric_label: str,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(timesteps, mean, label=f"{metric_label} ({n_seeds} seeds)")
    plt.fill_between(timesteps, mean - ci95, mean + ci95, alpha=0.25, label="95% CI")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_label)
    plt.title(f"Training Curve: {metric_label} with 95% CI")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    resolve_output_paths(args)

    params = train.Params.default()
    if params.USE_INFLATION_TARGETING:
        print(
            "[multiseed] Inflation targeting enabled; "
            f"lambda_inflation={format_lambda(params.lambda_inflation)}"
        )
    print(f"[multiseed] Run output root: {args.out_runs}")
    print(f"[multiseed] Model output root: {args.out_models}")

    clean_outputs(
        seeds=args.seeds,
        out_runs=args.out_runs,
        out_models=args.out_models,
        plot_file=args.plot_file,
        csv_file=args.csv_file,
    )
    metric_paths: List[Path] = []

    for seed in args.seeds:
        print(f"\n")
        run_name = f"seed_{seed}"
        print(f"[multiseed] Training {run_name}")
        eval_path = train.run_training(
            seed=seed,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            n_burn=args.n_burn,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval_episodes,
            use_vecnormalize=args.use_vecnormalize,
            log_dir=args.out_runs,
            model_dir=args.out_models,
            run_name=run_name,
        )
        if train.ENABLE_DISCOUNTED_EVAL:
            metric_path = eval_path if eval_path.name == "discounted_eval.csv" else eval_path.parent / "discounted_eval.csv"
            if not metric_path.exists():
                raise FileNotFoundError(
                    f"Missing discounted eval file for seed {seed}: {metric_path}. "
                    "Likely no eval pass was triggered; lower --eval-freq or increase --timesteps."
                )
            metric_paths.append(metric_path)

    if not train.ENABLE_DISCOUNTED_EVAL:
        print("[multiseed] Discounted eval disabled; skipping aggregate discounted-eval CSV and plot.")
        return

    curves = [load_discounted_tail_curve(path, args.tail_window) for path in metric_paths]
    if any(len(ts) == 0 for ts, _ in curves):
        raise ValueError("At least one seed has empty discounted eval data. Increase timesteps or decrease eval frequency.")

    timesteps = build_eval_timestep_grid(args.timesteps, args.eval_freq, args.n_envs)
    rewards = align_curves_to_grid(curves, timesteps)
    mean = np.nanmean(rewards, axis=0)
    n_obs = np.sum(~np.isnan(rewards), axis=0)
    std = np.full_like(mean, np.nan)
    valid_std = n_obs > 1
    if np.any(valid_std):
        std[valid_std] = np.nanstd(rewards[:, valid_std], axis=0, ddof=1)
    ci95 = np.full_like(mean, np.nan)
    valid_ci = n_obs > 1
    if np.any(valid_ci):
        ci95[valid_ci] = 1.96 * std[valid_ci] / np.sqrt(n_obs[valid_ci])
    metric_label = f"mean_discounted_reward_tail{args.tail_window}"

    write_summary_csv(args.csv_file, timesteps, mean, ci95, metric_label)
    plot_ci(args.plot_file, timesteps, mean, ci95, rewards.shape[0], metric_label)
    print(f"[multiseed] Saved CSV: {args.csv_file}")
    print(f"[multiseed] Saved plot: {args.plot_file}")


if __name__ == "__main__":
    main()
