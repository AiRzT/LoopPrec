"""Looped-MPM-Biot: Complete 2D & 3D Frequency-Domain + Time-Domain Residual-Driven Two-Phase MPM Framework."""
from looped_mpm.config import (
    BiotMPM3DConfig,
    BiotMPMConfig,
    TimeBiotMPM3DConfig,
    TimeBiotMPMConfig,
)
from looped_mpm.mpm_physics import (
    BatchedMPMBiot2D,
    MPMGridGeometry,
    generate_seabed_case,
    solve_case_exact_mpm,
)
from looped_mpm.mpm_time_physics import (
    BatchedTimeMPMBiot2D,
    make_time_geometry,
    simulate_time_trajectory_exact,
)
from looped_mpm.models import (
    LoopedMPMOperator,
    NaiveLoopedUNet,
    SinglePassUNet,
    count_parameters,
)
from looped_mpm.time_models import (
    AutoregressiveMPMUNet,
    DualLoopMPMOperator,
    SinglePassImplicitUNet,
)
from looped_mpm.solvers import (
    adaptive_looped_time_step,
    matrix_free_fgmres_time_step,
)
from looped_mpm.mpm_3d_physics import (
    BatchedMPMBiot3D,
    MPMGridGeometry3D,
    generate_seabed_case_3d,
    hsu_jeng_3d_analytical_seabed,
    solve_case_exact_mpm_3d,
)
from looped_mpm.mpm_3d_time_physics import (
    BatchedTimeMPMBiot3D,
    make_time_geometry_3d,
    simulate_time_trajectory_exact_3d,
)
from looped_mpm.models_3d import (
    AutoregressiveMPMUNet3D,
    DualLoopMPMOperator3D,
    LoopedMPMOperator3D,
    NaiveLoopedUNet3D,
    SinglePassImplicitUNet3D,
    SinglePassUNet3D,
)
from looped_mpm.solvers_3d import (
    adaptive_looped_time_step_3d,
    matrix_free_fgmres_time_step_3d,
)

__all__ = [
    "BiotMPMConfig",
    "TimeBiotMPMConfig",
    "BiotMPM3DConfig",
    "TimeBiotMPM3DConfig",
    "MPMGridGeometry",
    "BatchedMPMBiot2D",
    "BatchedTimeMPMBiot2D",
    "generate_seabed_case",
    "solve_case_exact_mpm",
    "make_time_geometry",
    "simulate_time_trajectory_exact",
    "SinglePassUNet",
    "NaiveLoopedUNet",
    "LoopedMPMOperator",
    "AutoregressiveMPMUNet",
    "SinglePassImplicitUNet",
    "DualLoopMPMOperator",
    "adaptive_looped_time_step",
    "matrix_free_fgmres_time_step",
    "MPMGridGeometry3D",
    "BatchedMPMBiot3D",
    "BatchedTimeMPMBiot3D",
    "generate_seabed_case_3d",
    "hsu_jeng_3d_analytical_seabed",
    "solve_case_exact_mpm_3d",
    "make_time_geometry_3d",
    "simulate_time_trajectory_exact_3d",
    "SinglePassUNet3D",
    "NaiveLoopedUNet3D",
    "LoopedMPMOperator3D",
    "AutoregressiveMPMUNet3D",
    "SinglePassImplicitUNet3D",
    "DualLoopMPMOperator3D",
    "adaptive_looped_time_step_3d",
    "matrix_free_fgmres_time_step_3d",
    "count_parameters",
]
