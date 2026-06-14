from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from candidate_eq import DEFAULT_TOL, compute_candidate_eq
from env_macro import utility_from_state
from params import Params


def _unwrap_vec_obs(vec_env: Any, obs: np.ndarray) -> np.ndarray:
    if hasattr(vec_env, "get_original_obs"):
        orig = vec_env.get_original_obs()
        if orig is not None:
            return orig
    return obs


def _extract_transition_obs(
    vec_env: Any,
    next_obs: np.ndarray,
    info: Dict[str, Any],
    done: bool,
) -> np.ndarray:
    if done and "terminal_observation" in info:
        terminal_obs = np.asarray(info["terminal_observation"], dtype=np.float64)
        if terminal_obs.ndim == 1:
            terminal_obs = terminal_obs[None, :]
        if hasattr(vec_env, "unnormalize_obs"):
            terminal_obs = np.asarray(vec_env.unnormalize_obs(terminal_obs), dtype=np.float64)
        return terminal_obs[0]
    return np.asarray(_unwrap_vec_obs(vec_env, next_obs)[0], dtype=np.float64)


def _tail_align(data: np.ndarray, last_n: int) -> np.ndarray:
    out = np.full((last_n, data.shape[1]), np.nan, dtype=np.float64)
    tail = data[-last_n:]
    out[-len(tail) :] = tail
    return out


def _mean_abs_rel_residual(values: np.ndarray, target: float) -> float:
    scale = max(abs(float(target)), 1e-12)
    return float(np.mean(np.abs(np.asarray(values, dtype=np.float64) - target) / scale))


def _mean_signed_rel_gap(values: np.ndarray, target: float) -> float:
    target_val = float(target)
    if abs(target_val) <= 1e-12:
        raise ValueError("Signed relative gap is undefined for a zero steady-state target.")
    return float(np.mean(np.asarray(values, dtype=np.float64) / target_val - 1.0))


class BurnInLoggingCallback(BaseCallback):
    def __init__(self, burn_in_steps: int) -> None:
        super().__init__()
        self.burn_in_steps = burn_in_steps
        self._burn_in_finished = burn_in_steps <= 0

    def _on_training_start(self) -> None:
        if self.burn_in_steps <= 0:
            print("[burn-in] Disabled (n_burn=0).")
            return

        print(
            "[burn-in] Active for the first "
            f"{self.burn_in_steps} training timesteps. "
            "SAC will sample random actions from the training env action space; "
            "those actions still go through the usual env.step() clipping and "
            "feasibility checks before being stored in replay."
        )

    def _on_step(self) -> bool:
        if self.burn_in_steps <= 0:
            self.logger.record("train/burn_in_active", 0.0)
            self.logger.record("train/burn_in_remaining_steps", 0.0)
            return True

        n_envs = self.training_env.num_envs if self.training_env is not None else 1
        step_started_at = max(self.num_timesteps - n_envs, 0)
        burn_in_active = float(step_started_at < self.burn_in_steps)
        remaining_steps = float(max(self.burn_in_steps - self.num_timesteps, 0))

        self.logger.record("train/burn_in_active", burn_in_active)
        self.logger.record("train/burn_in_remaining_steps", remaining_steps)

        if not self._burn_in_finished and self.num_timesteps >= self.burn_in_steps:
            self._burn_in_finished = True
            print(
                "[burn-in] Completed at "
                f"num_timesteps={self.num_timesteps}. "
                "Reverting to standard SAC stochastic action selection and gradient updates."
            )

        return True

    def _on_training_end(self) -> None:
        if self.burn_in_steps > 0 and not self._burn_in_finished:
            print(
                "[burn-in] Training ended before burn-in completed: "
                f"{self.num_timesteps}/{self.burn_in_steps} timesteps collected."
            )


class InfoMetricsCallback(BaseCallback):
    def __init__(self, log_every: int = 1000) -> None:
        super().__init__()
        self.log_every = log_every

    def _on_step(self) -> bool:
        if self.n_calls % self.log_every != 0:
            return True

        infos: List[Dict[str, Any]] = self.locals.get("infos", [])
        if not infos:
            return True

        keys = ["infeasible"]
        for key in keys:
            values = [info[key] for info in infos if key in info]
            if values:
                mean_val = sum(values) / len(values)
                self.logger.record(f"custom/{key}", mean_val)

        return True


class StopOnAbsorptionCallback(BaseCallback):
    def __init__(
        self,
        absorbing_state: Any | None,
        eval_freq: int = 10_000,
    ) -> None:
        super().__init__()
        self.absorbing_state = absorbing_state
        self.eval_freq = eval_freq
        self._stop_armed = False

    def _on_step(self) -> bool:
        if self.absorbing_state is None:
            return True

        locked_actions = np.asarray(getattr(self.absorbing_state, "locked_actions", []), dtype=bool)
        absorbed = locked_actions.size > 0 and bool(np.all(locked_actions))
        if not absorbed:
            return True

        if self.eval_freq <= 0:
            print(
                "[absorbing-stop] Full absorption reached at "
                f"num_timesteps={self.num_timesteps}. Stopping training."
            )
            return False

        on_eval_checkpoint = (self.n_calls % self.eval_freq == 0)
        if on_eval_checkpoint:
            if self._stop_armed:
                print(
                    "[absorbing-stop] Full absorption confirmed after one extra eval at "
                    f"num_timesteps={self.num_timesteps}. Stopping training."
                )
                return False
            self._stop_armed = True
            print(
                "[absorbing-stop] Full absorption reached at "
                f"num_timesteps={self.num_timesteps}. "
                "Running one extra eval checkpoint before stopping."
            )
        return True


class EvalStateActionCallback(BaseCallback):
    def __init__(
        self,
        eval_env: Any,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 5,
        deterministic: bool = True,
        log_prefix: str = "eval/state_action",
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.log_prefix = log_prefix

    def _unwrap_obs(self, obs: np.ndarray) -> np.ndarray:
        return _unwrap_vec_obs(self.eval_env, obs)

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        obs_sums: Optional[np.ndarray] = None
        act_sums: Optional[np.ndarray] = None
        count = 0

        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                obs_unwrapped = self._unwrap_obs(obs)[0]
                act = np.asarray(action)[0]

                if obs_sums is None:
                    obs_sums = np.zeros_like(obs_unwrapped, dtype=np.float64)
                    act_sums = np.zeros_like(act, dtype=np.float64)

                obs_sums += obs_unwrapped
                act_sums += act
                count += 1

                next_obs, _, done, _ = self.eval_env.step(action)
                if isinstance(done, (list, tuple, np.ndarray)):
                    done = bool(done[0])
                else:
                    done = bool(done)
                obs = next_obs

        if count == 0 or obs_sums is None or act_sums is None:
            return True

        obs_means = obs_sums / count
        act_means = act_sums / count

        for i, val in enumerate(obs_means):
            self.logger.record(f"{self.log_prefix}/obs_{i}_mean", float(val))
        for i, val in enumerate(act_means):
            self.logger.record(f"{self.log_prefix}/act_{i}_mean", float(val))

        return True


class EvalSteadyStateResidualCallback(BaseCallback):
    def __init__(
        self,
        eval_env: Any,
        params: Params,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 5,
        deterministic: bool = True,
        tail_window: int = 50,
        log_prefix: str = "eval/steady_state_residual",
        output_csv_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.params = params
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.tail_window = tail_window
        self.log_prefix = log_prefix
        self.output_csv_path = Path(output_csv_path) if output_csv_path else None
        self._steady_state = np.array(
            [
                params.m_ss,
                params.b_ss,
                params.pi_ss,
                params.c_ss,
                params.h_ss,
            ],
            dtype=np.float64,
        )
        self._u_ss = float(params.u_ss)

    def _append_csv(
        self,
        gap_summary: Dict[str, tuple[float, float]],
        residual_summary: Dict[str, tuple[float, float]],
    ) -> None:
        if self.output_csv_path is None:
            return

        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_csv_path.exists()
        with self.output_csv_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    [
                        "timesteps",
                        f"inflation_gap_tail{self.tail_window}_pct_mean",
                        f"inflation_gap_tail{self.tail_window}_pct_std",
                        f"bonds_gap_tail{self.tail_window}_pct_mean",
                        f"bonds_gap_tail{self.tail_window}_pct_std",
                        f"hours_gap_tail{self.tail_window}_pct_mean",
                        f"hours_gap_tail{self.tail_window}_pct_std",
                        f"utility_gap_tail{self.tail_window}_pct_mean",
                        f"utility_gap_tail{self.tail_window}_pct_std",
                        f"inflation_tail{self.tail_window}_mean",
                        f"inflation_tail{self.tail_window}_std",
                        f"bonds_tail{self.tail_window}_mean",
                        f"bonds_tail{self.tail_window}_std",
                        f"hours_tail{self.tail_window}_mean",
                        f"hours_tail{self.tail_window}_std",
                        f"utility_tail{self.tail_window}_mean",
                        f"utility_tail{self.tail_window}_std",
                        f"joint_max_tail{self.tail_window}_mean",
                        f"joint_max_tail{self.tail_window}_std",
                    ]
                )
            writer.writerow(
                [
                    int(self.num_timesteps),
                    gap_summary["inflation"][0],
                    gap_summary["inflation"][1],
                    gap_summary["bonds"][0],
                    gap_summary["bonds"][1],
                    gap_summary["hours"][0],
                    gap_summary["hours"][1],
                    gap_summary["utility"][0],
                    gap_summary["utility"][1],
                    residual_summary["inflation"][0],
                    residual_summary["inflation"][1],
                    residual_summary["bonds"][0],
                    residual_summary["bonds"][1],
                    residual_summary["hours"][0],
                    residual_summary["hours"][1],
                    residual_summary["utility"][0],
                    residual_summary["utility"][1],
                    residual_summary["joint_max"][0],
                    residual_summary["joint_max"][1],
                ]
            )

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        episode_residuals: Dict[str, List[float]] = {
            "inflation": [],
            "bonds": [],
            "hours": [],
            "utility": [],
            "joint_max": [],
        }
        episode_gaps_pct: Dict[str, List[float]] = {
            "inflation": [],
            "bonds": [],
            "hours": [],
            "utility": [],
        }

        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            states: List[np.ndarray] = []

            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                next_obs, _, done_arr, infos = self.eval_env.step(action)

                if isinstance(done_arr, (list, tuple, np.ndarray)):
                    done = bool(done_arr[0])
                else:
                    done = bool(done_arr)
                info = infos[0]
                states.append(_extract_transition_obs(self.eval_env, next_obs, info, done))
                obs = next_obs

            if not states:
                continue

            tail_states = np.asarray(states[-self.tail_window :], dtype=np.float64)
            tail_utility = np.asarray(
                [utility_from_state(state, self.params) for state in tail_states],
                dtype=np.float64,
            )

            residual_values = {
                "inflation": _mean_abs_rel_residual(tail_states[:, 2], self.params.pi_ss),
                "bonds": _mean_abs_rel_residual(tail_states[:, 1], self.params.b_ss),
                "hours": _mean_abs_rel_residual(tail_states[:, 4], self.params.h_ss),
                "utility": _mean_abs_rel_residual(tail_utility, self._u_ss),
            }
            gap_values_pct = {
                "inflation": 100.0 * _mean_signed_rel_gap(tail_states[:, 2], self.params.pi_ss),
                "bonds": 100.0 * _mean_signed_rel_gap(tail_states[:, 1], self.params.b_ss),
                "hours": 100.0 * _mean_signed_rel_gap(tail_states[:, 4], self.params.h_ss),
                "utility": 100.0 * _mean_signed_rel_gap(tail_utility, self._u_ss),
            }
            residual_values["joint_max"] = max(residual_values.values())

            for key, value in residual_values.items():
                episode_residuals[key].append(float(value))
            for key, value in gap_values_pct.items():
                episode_gaps_pct[key].append(float(value))

        if not episode_residuals["inflation"]:
            return True

        residual_summary: Dict[str, tuple[float, float]] = {}
        residual_summary_parts: List[str] = []
        for key, values in episode_residuals.items():
            mean_val = float(np.mean(values))
            std_val = float(np.std(values))
            metric_name = f"{key}_tail{self.tail_window}"
            self.logger.record(f"{self.log_prefix}/{metric_name}_mean", mean_val)
            self.logger.record(f"{self.log_prefix}/{metric_name}_std", std_val)
            residual_summary[key] = (mean_val, std_val)
            residual_summary_parts.append(f"{key}={mean_val:.3e} +/- {std_val:.3e}")

        gap_summary: Dict[str, tuple[float, float]] = {}
        gap_summary_parts: List[str] = []
        for key, values in episode_gaps_pct.items():
            mean_val = float(np.mean(values))
            std_val = float(np.std(values))
            metric_name = f"{key}_gap_tail{self.tail_window}_pct"
            self.logger.record(f"{self.log_prefix}/{metric_name}_mean", mean_val)
            self.logger.record(f"{self.log_prefix}/{metric_name}_std", std_val)
            gap_summary[key] = (mean_val, std_val)
            gap_summary_parts.append(f"{key}={mean_val:.3e}% +/- {std_val:.3e}%")

        self._append_csv(gap_summary, residual_summary)

        print(
            "Eval steady-state gaps "
            f"num_timesteps={self.num_timesteps}, "
            + ", ".join(gap_summary_parts)
        )
        print(
            "Eval steady-state residuals "
            f"num_timesteps={self.num_timesteps}, "
            + ", ".join(residual_summary_parts)
        )

        return True


class Stage2PolicyEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env: Any,
        params: Params,
        seed: int,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 10,
        deterministic: bool = True,
        tail_window: int = 50,
        classification_tol: float = DEFAULT_TOL,
        output_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.params = params
        self.seed = int(seed)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.tail_window = tail_window
        self.classification_tol = float(classification_tol)
        self.output_dir = Path(output_dir) if output_dir else None
        self._episode_summary_path = (
            self.output_dir / "stage2_eval_episode_summary.csv"
            if self.output_dir is not None
            else None
        )
        self._checkpoint_summary_path = (
            self.output_dir / "stage2_eval_checkpoint_summary.csv"
            if self.output_dir is not None
            else None
        )

    @staticmethod
    def _append_rows(path: Optional[Path], fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
        if path is None or not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _classification_flags(summary: Dict[str, float | bool | int]) -> tuple[bool, bool, str]:
        is_full = bool(summary["is_full_ce"])
        is_partial = bool(summary["is_partial_ce"]) and not is_full
        if is_full:
            classification = "full_state_stationary"
        elif is_partial:
            classification = "partial_state_stationary"
        else:
            classification = "non_stationary"
        return is_full, is_partial, classification

    @staticmethod
    def _rows_from_tail_arrays(states: np.ndarray, actions: np.ndarray) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for state_t, action_t in zip(states, actions):
            row = {f"obs_{i}": float(state_t[i]) for i in range(states.shape[1])}
            row.update({f"act_{i}": float(action_t[i]) for i in range(actions.shape[1])})
            rows.append(row)
        return rows

    def _episode_summary_row(self, episode_idx: int, tail_states: np.ndarray, tail_actions: np.ndarray) -> Dict[str, Any]:
        ce = compute_candidate_eq(
            self._rows_from_tail_arrays(tail_states, tail_actions),
            self.params,
            tail_n=int(len(tail_states)),
            tol=self.classification_tol,
        )
        return {
            "seed": self.seed,
            "timesteps": int(self.num_timesteps),
            "eval_episode": int(episode_idx),
            "stage_number": int(self.params.STAGE_NUMBER),
            "tail_window_requested": int(self.tail_window),
            "tail_window_used": int(len(tail_states)),
            "m_tail_mean": float(ce["m"]),
            "pi_tail_mean": float(ce["pi"]),
        }

    def _checkpoint_summary_row(
        self,
        episode_rows: List[Dict[str, Any]],
        mean_states: np.ndarray,
        mean_actions: np.ndarray,
    ) -> Dict[str, Any]:
        ce = compute_candidate_eq(
            self._rows_from_tail_arrays(mean_states, mean_actions),
            self.params,
            tail_n=int(len(mean_states)),
            tol=self.classification_tol,
        )
        is_full, is_partial, classification = self._classification_flags(ce)
        return {
            "seed": self.seed,
            "timesteps": int(self.num_timesteps),
            "stage_number": int(self.params.STAGE_NUMBER),
            "classification_tol": self.classification_tol,
            "n_eval_episodes_completed": int(len(episode_rows)),
            "tail_window_requested": int(self.tail_window),
            "tail_window_used": int(len(mean_states)),
            "m_tail_std_across_episodes": float(np.std([row["m_tail_mean"] for row in episode_rows])),
            "pi_tail_std_across_episodes": float(np.std([row["pi_tail_mean"] for row in episode_rows])),
            "m_tail_mean": float(ce["m"]),
            "pi_tail_mean": float(ce["pi"]),
            "is_full_state_stationary": is_full,
            "is_partial_state_stationary": is_partial,
            "classification": classification,
        }

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        episode_rows: List[Dict[str, Any]] = []
        aligned_state_tails: List[np.ndarray] = []
        aligned_action_tails: List[np.ndarray] = []

        for episode_idx in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            obs_seq: List[np.ndarray] = []
            act_seq: List[np.ndarray] = []

            while not done:
                obs_curr = np.asarray(_unwrap_vec_obs(self.eval_env, obs)[0], dtype=np.float64).copy()
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                action_curr = np.asarray(action[0], dtype=np.float64).copy()

                next_obs, _, done_arr, _ = self.eval_env.step(action)
                done = bool(done_arr[0]) if isinstance(done_arr, (list, tuple, np.ndarray)) else bool(done_arr)

                obs_seq.append(obs_curr)
                act_seq.append(action_curr)
                obs = next_obs

            if not obs_seq:
                continue

            states = np.asarray(obs_seq, dtype=np.float64)
            actions = np.asarray(act_seq, dtype=np.float64)
            tail_states = states[-self.tail_window :]
            tail_actions = actions[-self.tail_window :]

            episode_rows.append(
                self._episode_summary_row(episode_idx=episode_idx, tail_states=tail_states, tail_actions=tail_actions)
            )
            aligned_state_tails.append(_tail_align(states, self.tail_window))
            aligned_action_tails.append(_tail_align(actions, self.tail_window))

        if not episode_rows:
            return True

        aligned_state_arr = np.stack(aligned_state_tails, axis=0)
        aligned_action_arr = np.stack(aligned_action_tails, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_states = np.nanmean(aligned_state_arr, axis=0)
            mean_actions = np.nanmean(aligned_action_arr, axis=0)
        valid_mask = np.isfinite(mean_states).all(axis=1) & np.isfinite(mean_actions).all(axis=1)
        mean_states = mean_states[valid_mask]
        mean_actions = mean_actions[valid_mask]
        if mean_states.size == 0 or mean_actions.size == 0:
            return True

        checkpoint_row = self._checkpoint_summary_row(episode_rows, mean_states, mean_actions)

        self.logger.record("eval/stage2/m_tail_mean", float(checkpoint_row["m_tail_mean"]))
        self.logger.record("eval/stage2/pi_tail_mean", float(checkpoint_row["pi_tail_mean"]))
        self.logger.record(
            "eval/stage2/m_tail_std_across_episodes",
            float(checkpoint_row["m_tail_std_across_episodes"]),
        )
        self.logger.record(
            "eval/stage2/pi_tail_std_across_episodes",
            float(checkpoint_row["pi_tail_std_across_episodes"]),
        )

        episode_fieldnames = list(episode_rows[0].keys())
        checkpoint_fieldnames = list(checkpoint_row.keys())
        self._append_rows(self._episode_summary_path, episode_fieldnames, episode_rows)
        self._append_rows(self._checkpoint_summary_path, checkpoint_fieldnames, [checkpoint_row])

        print(
            "Stage-2 eval "
            f"num_timesteps={self.num_timesteps}, "
            f"classification={checkpoint_row['classification']}, "
            f"pi_bar={checkpoint_row['pi_tail_mean']:.6f}, "
            f"m_bar={checkpoint_row['m_tail_mean']:.6f}, "
            f"episodes={len(episode_rows)}"
        )
        return True


class DiscountedEvalReturnCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        eval_freq,
        n_eval_episodes,
        gamma,
        deterministic=True,
        tail_window: int = Params.horizon,
        output_csv_path: Optional[str] = None,
    ):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.gamma = gamma
        self.deterministic = deterministic
        self.tail_window = tail_window
        self.output_csv_path = Path(output_csv_path) if output_csv_path else None

    def _append_csv(
        self,
        mean_disc: float,
        std_disc: float,
        mean_disc_tail: float,
        std_disc_tail: float,
    ) -> None:
        if self.output_csv_path is None:
            return
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_csv_path.exists()
        with self.output_csv_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    [
                        "timesteps",
                        "mean_discounted_reward",
                        "std_discounted_reward",
                        f"mean_discounted_reward_tail{self.tail_window}",
                        f"std_discounted_reward_tail{self.tail_window}",
                    ]
                )
            writer.writerow(
                [
                    int(self.num_timesteps),
                    float(mean_disc),
                    float(std_disc),
                    float(mean_disc_tail),
                    float(std_disc_tail),
                ]
            )

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and (self.n_calls % self.eval_freq == 0):
            disc_returns, disc_tail_returns = [], []

            for _ in range(self.n_eval_episodes):
                obs = self.eval_env.reset()
                done = False
                t = 0
                disc_sum = 0.0
                rewards: List[float] = []

                while not done:
                    action, _ = self.model.predict(obs, deterministic=self.deterministic)
                    obs, reward, done, _ = self.eval_env.step(action)

                    r = float(reward[0])
                    rewards.append(r)
                    disc_sum += (self.gamma ** t) * r
                    t += 1
                    done = bool(done[0])

                disc_returns.append(disc_sum)
                tail_rewards = rewards[-self.tail_window :]
                if tail_rewards:
                    tail_disc = np.mean([(self.gamma ** i) * r_i for i, r_i in enumerate(tail_rewards)])
                else:
                    tail_disc = 0.0
                disc_tail_returns.append(float(tail_disc))

            mean_disc = float(np.mean(disc_returns))
            std_disc = float(np.std(disc_returns))
            mean_disc_tail = float(np.mean(disc_tail_returns))
            std_disc_tail = float(np.std(disc_tail_returns))
            self.logger.record("eval/mean_discounted_reward", mean_disc)
            self.logger.record(f"eval/mean_discounted_reward_tail{self.tail_window}", mean_disc_tail)
            self._append_csv(mean_disc, std_disc, mean_disc_tail, std_disc_tail)
            print(
                f"Eval discounted reward (gamma={self.gamma}) "
                f"num_timesteps={self.num_timesteps}, "
                f"episode_reward={mean_disc:.2f} +/- {std_disc:.2f}"
                f", tail{self.tail_window}={mean_disc_tail:.2f} +/- {std_disc_tail:.2f}"
                f"\n"
            )

        return True
