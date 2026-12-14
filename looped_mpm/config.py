"""Unified configurations for 2D & 3D Frequency-Domain and Time-Domain Two-Phase Biot MPM."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BiotMPMConfig:
    """2D Frequency-Domain Harmonic Two-Phase Biot MPM Configuration."""
    lx: float = 1.80
    hs: float = 0.60
    water_depth: float = 0.50
    pipe_radius: float = 0.06
    nx_node: int = 64
    nz_node: int = 32
    n_sub: int = 3
    shear_modulus: float = 1.0e7
    poisson: float = 0.32
    gamma_w: float = 9810.0
    storage: float = 1.0112e-7

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)


@dataclass(frozen=True)
class TimeBiotMPMConfig:
    """2D Time-Domain Implicit Two-Phase u-p MPM Configuration with Cyclic Liquefaction Softening."""
    lx: float = 1.80
    hs: float = 0.60
    water_depth: float = 0.50
    pipe_radius: float = 0.06
    nx_node: int = 64
    nz_node: int = 32
    n_sub: int = 3
    shear_modulus: float = 1.0e7       # initial drained G0 [Pa]
    poisson: float = 0.32
    gamma_w: float = 9810.0
    storage: float = 2.5e-7            # effective pore-fluid compressibility S [Pa^-1]
    steps_per_wave: int = 8            # dt = T / 8 (~0.175 s, ~10^4x larger than explicit CFL!)
    n_steps_train_traj: int = 16       # 2 wave cycles used to sample single-step training transitions
    n_steps_test_rollout: int = 40     # 5 full wave cycles for long-horizon rollout test (2.5x training!)
    liq_buildup_rate: float = 0.38     # cyclic shear pore-pressure generation coefficient
    max_damage_ru: float = 0.80        # upper cap on residual liquefaction ratio r_u
    softening_alpha: float = 0.72      # G_ep / G0 = 1 - softening_alpha * r_u
    pipe_spring_k_star: float = 8.0    # dimensionless soil/trench restraint stiffness for pipe uplift

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)


@dataclass(frozen=True)
class BiotMPM3DConfig:
    """3D Frequency-Domain Oblique-Wave Two-Phase Biot MPM Configuration."""
    lx: float = 1.60               # x-width [m]
    ly: float = 1.20               # y-length along pipe axis [m]
    hs: float = 0.60               # seabed thickness [m]
    water_depth: float = 0.50      # water depth [m]
    pipe_radius: float = 0.08      # pipe radius R [m] (D = 0.16 m)
    nx_node: int = 24              # background grid nodes in x
    ny_node: int = 12              # background grid nodes in y
    nz_node: int = 16              # background grid nodes in z
    n_sub: int = 2                 # n_sub^3 = 8 material points per H8 cell
    shear_modulus: float = 1.0e7   # G0 [Pa]
    poisson: float = 0.32          # drained Poisson's ratio
    gamma_w: float = 9810.0        # unit weight of water [N/m^3]
    storage: float = 1.0112e-7     # fluid compressibility S [Pa^-1]

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)


@dataclass(frozen=True)
class TimeBiotMPM3DConfig:
    """3D Time-Domain Implicit Two-Phase u-p MPM Configuration with Cyclic Liquefaction Softening."""
    lx: float = 1.60
    ly: float = 1.20
    hs: float = 0.60
    water_depth: float = 0.50
    pipe_radius: float = 0.08
    nx_node: int = 24
    ny_node: int = 12
    nz_node: int = 16
    n_sub: int = 2
    shear_modulus: float = 1.0e7
    poisson: float = 0.32
    gamma_w: float = 9810.0
    storage: float = 2.5e-7
    steps_per_wave: int = 8
    n_steps_train_traj: int = 12   # 1.5 wave cycles for training transition sampling
    n_steps_test_rollout: int = 24 # 3.0 full wave cycles for closed-loop rollout (2x extrap)
    liq_buildup_rate: float = 0.38
    max_damage_ru: float = 0.80
    softening_alpha: float = 0.72
    pipe_spring_k_star: float = 8.0

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)
