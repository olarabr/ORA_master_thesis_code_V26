from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from params import Params


def setup_initial_state(params: Params, rng: np.random.Generator, make_extreme: bool = False) -> np.ndarray:
    shocks = rng.normal(0, 5e-2, size=3)
    shock_pi = rng.normal(0, 1e-2)
    epsilon_y = rng.normal(1, 5e-2)

    h_init = params.h_ss + shocks[2]
    c_init = h_init * epsilon_y

    if make_extreme:
        shocks[0] = rng.normal(0, 1.5)
        shocks[1] = rng.normal(0, 1.5)

        if params.m_ss + shocks[0] <= 0.0:
            shocks[0] = -1

    initial_state = np.array(
        [
            params.m_ss + shocks[0],
            params.b_ss + shocks[1],
            params.pi_ss + shock_pi,
            c_init,
            h_init,
        ],
        dtype=np.float64,
    )
    initial_state = np.clip(initial_state, 1e-8, None)
    return initial_state


def boe_initial_state(params: Params, rng: np.random.Generator) -> np.ndarray:
    state_low = np.array([1.670, 3.960, 1.005, 0.995, 0.990])
    state_high = np.array([1.750, 4.040, 1.015, 1.005, 1.010])
    return rng.uniform(state_low, state_high).astype(np.float64)


def sample_shocks(rng: np.random.Generator, use_rd: bool = True) -> np.ndarray:
    epsilon_tau = rng.lognormal(0, 8e-3) - 1
    epsilon_R = rng.normal(1, 1e-3)
    epsilon_y = rng.normal(1, 1e-2)

    if use_rd:
        return np.array([epsilon_tau, epsilon_R, epsilon_y], dtype=np.float64)
    return np.array([0, 1, 1], dtype=np.float64)


def mp_rule(pi: float, params: Params) -> float:
    R = (params.R_star - 1) * (pi / params.pi_star)**(params.A*params.R_star / (params.R_star - 1))
    return R


def transition(
    state: np.ndarray,
    action: np.ndarray,
    shocks: np.ndarray,
    epsilon_R_prev: float,
    params: Params,
) -> np.ndarray:
    c_act, b_act, h_act = action[0], action[1], action[2]
    epsilon_tau, _, epsilon_y = shocks[0], shocks[1], shocks[2]

    m_prev, b_prev, pi_prev = state[0], state[1], state[2]

    y = h_act * epsilon_y
    pi = c_act / y
    c = c_act / pi
    b = b_act / pi
    tax = params.gamma_0 + params.gamma_p * b_prev + epsilon_tau
    r_prev = 1 + mp_rule(pi_prev, params) * epsilon_R_prev
    m = (m_prev + r_prev * b_prev) / pi - b - tax

    return np.array([m, b, pi, c, h_act], dtype=np.float64)


def reward_fn(
    state: np.ndarray,
    action: np.ndarray,
    next_state: np.ndarray,
    params: Params,
) -> float:
    return utility_from_state(next_state, params)


def utility_from_state(state: np.ndarray, params: Params) -> float:
    eps = 1e-6
    consumption = max(float(state[3]), eps)
    money_holdings = float(state[0])
    labor_supply = max(float(state[4]), eps)

    reward_1 = consumption**(1 - params.sigma) / (1 - params.sigma)
    reward_2 = params.chi * money_holdings**(1 - params.sigma) / (1 - params.sigma)
    reward_3 = - (labor_supply**(1 + params.phi)) / (1 + params.phi)

    if params.USE_INFLATION_TARGETING:
        return float(reward_1 + reward_2 + reward_3 - params.lambda_inflation * (state[2] - params.pi_star)**2)

    return float(reward_1 + reward_2 + reward_3)


def feasibility_checks(
    state: np.ndarray,
    action: np.ndarray,
    next_state: np.ndarray,
    interest_rate: float,
    params: Params,
) -> Tuple[bool, float, Dict[str, Any]]:
    terminated = False
    info = {}

    c_act, b_act, h_act = float(action[0]), float(action[1]), float(action[2])

    if (
        (c_act < params.c_min) or (c_act > params.c_max)
        or (b_act < params.b_min) or (b_act > params.b_max)
        or (h_act < params.h_min) or (h_act > params.h_max)
    ):
        terminated = True
        info["infeasible"] = True
        info["infeasible_reason"] = "action_out_of_bounds"

    if not terminated and (
        (not np.isfinite(next_state).all())
        or (not np.isfinite(interest_rate))
        or (float(next_state[2]) > 2.0)
        or (float(interest_rate) > 10.0)
        or (float(next_state[0]) > 1e9)
    ):
        terminated = True
        info["infeasible"] = True
        info["infeasible_reason"] = (
            f"unstable_transition_m={next_state[0]}_pi={next_state[2]}_r={interest_rate}"
        )

    if (
        not terminated
        and params.STAGE_NUMBER == 2
        and not params.ALLOW_DEFLATION
        and float(next_state[2]) < 1.0
    ):
        terminated = True
        info["infeasible"] = True
        info["infeasible_reason"] = f"deflation_pi={next_state[2]}"

    return terminated, -1e4, info if info else {"infeasible": False}


def check_absorbing_band(action: np.ndarray, params: Params) -> np.ndarray:
    targets = np.array(
        [params.c_ss_act, params.b_ss_act, params.h_ss_act],
        dtype=np.float64,
    )
    rel_gap = np.abs((np.asarray(action, dtype=np.float64) - targets) / targets)
    return rel_gap <= params.absorbing_tol_rel


def compute_bond_adjustment(state: np.ndarray, params: Params) -> float:
    pi_ss = params.pi_ss
    m_ss = params.m_ss
    b_ss = params.b_ss
    gamma_0 = params.gamma_0
    gamma_p = params.gamma_p
    R_star = params.R_star

    m = state[0]

    b_es = pi_ss * (m_ss + b_ss + gamma_0 - m / pi_ss) / \
        (R_star - gamma_p * pi_ss)
    b_act_es = pi_ss * b_es

    return float(b_act_es)


def apply_absorbing_rule(
    state: np.ndarray,
    action: np.ndarray,
    locked_actions: np.ndarray,
    params: Params,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    ss_action = np.array(
        [params.c_ss_act, params.b_ss_act, params.h_ss_act],
        dtype=np.float64,
    )
    locked_actions = np.asarray(locked_actions, dtype=bool)

    if np.all(locked_actions):
        return ss_action, locked_actions.copy(), False

    updated_locked_actions = locked_actions.copy()
    updated_locked_actions |= check_absorbing_band(action, params)

    effective_action = np.asarray(action, dtype=np.float64).copy()
    effective_action[updated_locked_actions] = ss_action[updated_locked_actions]

    bridge_this_step = bool(np.all(updated_locked_actions) and not np.all(locked_actions))
    if bridge_this_step:
        effective_action[1] = compute_bond_adjustment(state, params)

    return effective_action, updated_locked_actions, bridge_this_step


@dataclass
class AbsorbingState:
    locked_actions: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=bool)
    )


class MacroEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        params: Params | None = None,
        seed: int | None = None,
        absorbing_state: AbsorbingState | None = None,
        allow_lock_updates: bool = True,
    ) -> None:
        super().__init__()
        self.params = params or Params.default()
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._epsilon_R_prev = 1.0
        self._absorbing_state = absorbing_state or AbsorbingState()
        self._allow_lock_updates = bool(allow_lock_updates)
        self._absorbed = False
        self._absorbing_step: int | None = None

        obs_low = np.array([1.5, 3.0, 0.95, 0.90, 0.90])
        obs_high = np.array([2.3, 5.0, 1.015, 1.1, 1.1])
        self.observation_space = gym.spaces.Box(low=obs_low, high=obs_high, dtype=np.float64)

        act_low = np.array([self.params.c_min, self.params.b_min, self.params.h_min])
        act_high = np.array([self.params.c_max, self.params.b_max, self.params.h_max])
        self.action_space = gym.spaces.Box(low=act_low, high=act_high, dtype=np.float64)

        if self.params.STAGE_NUMBER == 1:
            self._state = boe_initial_state(self.params, self._rng)
        else:
            self._state = setup_initial_state(self.params, self._rng)

    def _get_obs(self) -> np.ndarray:
        return self._state.copy()

    def _reset_absorbing_state(self) -> None:
        self._absorbed = bool(np.all(self._absorbing_state.locked_actions))
        self._absorbing_step = None

    def reset(
        self,
        *,
        seed: int | None = None,
        params: Params | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step = 0
        self._epsilon_R_prev = 1.0
        self._reset_absorbing_state()

        if self.params.STAGE_NUMBER == 1:
            self._state = boe_initial_state(self.params, self._rng)
        else:
            self._state = setup_initial_state(self.params, self._rng)

        return self._get_obs(), {}


    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step += 1
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        effective_action = action
        bridge_this_step = False

        if self.params.use_absorbing_state:
            if self._allow_lock_updates:
                effective_action, locked_actions, bridge_this_step = apply_absorbing_rule(
                    self._state, action, self._absorbing_state.locked_actions, self.params
                )
                self._absorbing_state.locked_actions = locked_actions
                self._absorbed = bool(np.all(locked_actions))
                if bridge_this_step:
                    self._absorbing_step = self._step
                elif self._absorbed and self._step == 1:
                    effective_action = np.asarray(effective_action, dtype=np.float64).copy()
                    effective_action[1] = compute_bond_adjustment(self._state, self.params)
                    self._absorbing_step = self._step
            else:
                locked_actions = np.asarray(self._absorbing_state.locked_actions, dtype=bool)
                ss_action = np.array(
                    [self.params.c_ss_act, self.params.b_ss_act, self.params.h_ss_act],
                    dtype=np.float64,
                )
                effective_action = np.asarray(action, dtype=np.float64).copy()
                effective_action[locked_actions] = ss_action[locked_actions]
                self._absorbed = bool(np.all(locked_actions))
                if self._absorbed and self._step == 1:
                    effective_action[1] = compute_bond_adjustment(self._state, self.params)
                    self._absorbing_step = self._step
        effective_action = np.clip(effective_action, self.action_space.low, self.action_space.high)

        shocks = sample_shocks(self._rng, use_rd=self.params.use_rd)
        epsilon_R_curr = float(shocks[1])
        next_state = transition(self._state, effective_action, shocks, self._epsilon_R_prev, self.params)
        reward = reward_fn(self._state, effective_action, next_state, self.params)
        interest_rate = 1 + mp_rule(float(next_state[2]), self.params) * epsilon_R_curr

        terminated, penalty_reward, info_updates = feasibility_checks(
            self._state, effective_action, next_state, interest_rate, self.params
        )
        if terminated:
            reward += penalty_reward

        truncated = (not terminated) and (self._step >= self.params.horizon)

        info: Dict[str, Any] = {}
        if info_updates:
            info.update(info_updates)
        info["interest_rate"] = float(interest_rate)
        info["absorbed"] = bool(self._absorbed)
        info["absorbing_step"] = self._absorbing_step

        if truncated:
            info["TimeLimit.truncated"] = True
            info["terminal_observation"] = np.asarray(next_state, dtype=np.float64).copy()

        self._state = np.asarray(next_state, dtype=np.float64)
        self._epsilon_R_prev = epsilon_R_curr
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info
