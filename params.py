"""Parameter dataclass for the macro environment."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Placeholder parameter container.

    Replace these with your model parameters.
    """

    horizon: int = 1000
    obs_dim: int = 5
    act_dim: int = 3

    beta = 0.99  # discount factor
    sigma = 3.0  # intertemporal elasticity of substitution
    phi = 1.0 # inverse of Frisch elasticity of labor supply
    chi = 0.1 # relative preference weight for cash holdings
    gamma_p = 0.02 # passive fiscal policy response
    gamma_0 = -0.0566 # autonomous fiscal policy component
    A = 1.3 # taylor rule parameter
    pi_star = 1.010 # target inflation
    R_star = pi_star / beta


    # Stage 2
    c_min : float = 0.970
    c_max : float = 1.050
    b_min : float = 1.000
    b_max : float = 8.000
    h_min : float = 0.960
    h_max : float = 1.050

    # Stage 1
    # c_min : float = 1.005
    # c_max : float = 1.015
    # b_min : float = 4.000
    # b_max : float = 4.080
    # h_min : float = 0.990
    # h_max : float = 1.010
    


    # State initialization steady states AMP-PFP
    m_ss : float = 1.7157
    b_ss : float = 4.0
    pi_ss : float = 1.01
    h_ss : float = 1.0
    c_ss : float = 1.0
    u_ss : float = -1.0170

    b_ss_act = 4.04
    c_ss_act = 1.01
    h_ss_act = 1.0

    use_rd : bool = False
    use_absorbing_state : bool = False
    absorbing_tol_rel : float = 1e-4


    STAGE_NUMBER : int = 2 # 1 or 2

    if STAGE_NUMBER == 2 and use_absorbing_state:
        raise ValueError("STAGE_NUMBER cannot be 2 if use_absorbing_state is True")
    
    if STAGE_NUMBER == 2:
        ALLOW_DEFLATION = True
    
    USE_INFLATION_TARGETING = False
    lambda_inflation = 5_000 # 50, 100, 250, 1000


    @staticmethod
    def default() -> "Params":
        """Return default parameters."""
        return Params()
