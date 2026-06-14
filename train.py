# Utility imports
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

# DRL imports
import gymnasium as gym
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

# Custom imports
from callbacks import (
    BurnInLoggingCallback,
    DiscountedEvalReturnCallback,
    EvalSteadyStateResidualCallback,
    InfoMetricsCallback,
    Stage2PolicyEvalCallback,
    StopOnAbsorptionCallback,
)
from env_macro import AbsorbingState, MacroEnv
from params import Params


LR_DECAY_INTERVAL = 10_000
def boe_learning_rate(total_timesteps: int) -> Callable[[float], float]:
    def schedule(progress_remaining: float) -> float:
        steps_done = int(round((1.0 - progress_remaining) * total_timesteps))
        n_learn = max(1, steps_done // LR_DECAY_INTERVAL)
        return LEARNING_RATE / n_learn

    return schedule


# Hyperparameters 
TOTAL_TIMESTEPS = int(1.5e6)
N_ENVS = 1 # keep fixed
GRADIENT_STEPS = 1 # keep fixed
SEED = 1
N_BURN = 10_000

LEARNING_RATE = 3e-8
USE_BOE_LR_DECAY = True


BATCH_SIZE = 256
BUFFER_SIZE = int(2.5e4)
GAMMA = Params.beta # same as discount factor in agents utility
TAU = 0.005 # 0.005 default
ENT_COEF = "auto"

NET_ARCH_SEPARATE: Optional[Dict[str, List[int]]] = dict(
    pi=[32, 32, 32], 
    qf=[32, 32])
ACTIVATION_FN = th.nn.ReLU

USE_VECNORMALIZE = False
EVAL_FREQ = 10_000 # update when training history is not so important
N_EVAL_EPISODES = 5
EVAL_USE_RD = False
ENABLE_DISCOUNTED_EVAL = True # Standard True
ENABLE_STEADY_STATE_EVAL = True # Standard True

LOG_DIR = Path("runs")
MODEL_DIR = Path("models")

# Helper functions
def make_env(
    params: Params,
    absorbing_state: Optional[AbsorbingState] = None,
    *,
    allow_lock_updates: bool = True,
) -> gym.Env:
    env = MacroEnv(
        params=params,
        absorbing_state=absorbing_state,
        allow_lock_updates=allow_lock_updates,
    )
    return Monitor(env)


def build_policy_kwargs() -> Dict:
    return {"net_arch": NET_ARCH_SEPARATE, "activation_fn": ACTIVATION_FN}
    

# Main training loop
def run_training(
    *,
    seed: int = SEED,
    total_timesteps: int = TOTAL_TIMESTEPS,
    n_envs: int = N_ENVS,
    n_burn: int = N_BURN,
    eval_freq: int = EVAL_FREQ,
    n_eval_episodes: int = N_EVAL_EPISODES,
    use_vecnormalize: bool = USE_VECNORMALIZE,
    log_dir: Path = LOG_DIR,
    model_dir: Path = MODEL_DIR,
    run_name: Optional[str] = None,
) -> Path:
    if n_burn < 0:
        raise ValueError(f"n_burn must be non-negative, got {n_burn}.")
    if n_envs <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}.")
    if n_burn % n_envs != 0:
        raise ValueError(
            f"n_burn={n_burn} must be divisible by n_envs={n_envs}. "
            "SB3 collects off-policy rollouts in VecEnv batches, so using a multiple "
            "of n_envs keeps the burn-in length exact in environment transitions."
        )

    run_log_dir = log_dir / run_name if run_name else log_dir
    run_model_dir = model_dir / run_name if run_name else model_dir
    run_log_dir.mkdir(parents=True, exist_ok=True)
    run_model_dir.mkdir(parents=True, exist_ok=True)

    params = Params.default()
    absorbing_state = AbsorbingState() if params.use_absorbing_state else None
    vec_env = make_vec_env(
        lambda: make_env(params, absorbing_state, allow_lock_updates=False),
        n_envs=n_envs,
        seed=seed,
    )

    if use_vecnormalize:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Keep eval resets randomized, but disable exogenous shocks in callback eval rollouts.
    eval_params = replace(params, use_rd=EVAL_USE_RD)

    eval_env = make_vec_env(
        lambda: make_env(eval_params, absorbing_state, allow_lock_updates=True),
        n_envs=1,
        seed=seed + 1,
    )
    
    if use_vecnormalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env.training = False
        eval_env.norm_reward = False

    info_callback = InfoMetricsCallback(log_every=10_000)
    burn_in_callback = BurnInLoggingCallback(burn_in_steps=n_burn)

    residual_callback = (
        EvalSteadyStateResidualCallback(
            eval_env=eval_env,
            params=eval_params,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            tail_window=50,
            output_csv_path=str(run_log_dir / "eval" / "steady_state_eval.csv"),
        )
        if ENABLE_STEADY_STATE_EVAL
        else None
    )
    stage2_eval_callback = (
        Stage2PolicyEvalCallback(
            eval_env=eval_env,
            params=eval_params,
            seed=seed,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            tail_window=50,
            output_dir=str(run_log_dir / "eval"),
        )
        if params.STAGE_NUMBER == 2
        else None
    )
    stop_on_absorption_callback = (
        StopOnAbsorptionCallback(
            absorbing_state=absorbing_state,
            eval_freq=eval_freq,
        )
        if params.use_absorbing_state
        else None
    )

    learning_rate = boe_learning_rate(total_timesteps) if USE_BOE_LR_DECAY else LEARNING_RATE

    model = SAC(
        "MlpPolicy",
        vec_env,
        verbose=0,
        tensorboard_log=str(run_log_dir),
        learning_rate=learning_rate,
        gradient_steps=GRADIENT_STEPS,
        batch_size=BATCH_SIZE,
        buffer_size=BUFFER_SIZE,
        learning_starts=n_burn,
        gamma=GAMMA,
        tau=TAU,
        ent_coef=ENT_COEF,
        policy_kwargs=build_policy_kwargs(),
        seed=seed,
        device="auto"
    )

    disc_eval_callback = (
        DiscountedEvalReturnCallback(
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            gamma=GAMMA,
            deterministic=True,
            tail_window=50,
            output_csv_path=str(run_log_dir / "eval" / "discounted_eval.csv"),
        )
        if ENABLE_DISCOUNTED_EVAL
        else None
    )

    callbacks = [info_callback, burn_in_callback]
    if disc_eval_callback is not None:
        callbacks.append(disc_eval_callback)
    if residual_callback is not None:
        callbacks.append(residual_callback)
    if stage2_eval_callback is not None:
        callbacks.append(stage2_eval_callback)
    if stop_on_absorption_callback is not None:
        callbacks.append(stop_on_absorption_callback)

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
    )

    model_path = run_model_dir / "sac_macro"
    model.save(model_path)
    if use_vecnormalize:
        vec_env.save(str(run_model_dir / "vecnormalize.pkl"))

    vec_env.close()
    eval_env.close()
    return run_log_dir / "eval" / "discounted_eval.csv"


def main() -> None:
    run_training()



if __name__ == "__main__":
    main()
