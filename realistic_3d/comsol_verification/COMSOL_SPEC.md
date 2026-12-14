# Realistic 3D Wave-Flume Biot Benchmark Specification for COMSOL Multiphysics 6.4

## 1. Domain & Coordinate System (True Sun 2019 / Sumer 2006 Wave-Flume Scale)
- Soil box: `x in [-1.60, +1.60] m` (`Lx = 3.20 m`, ~1.30 wavelengths for Sun Test 10), `y in [-0.60, +0.60] m` (`Ly = 1.20 m`), `z in [0, 0.58] m` (`Hs = 0.58 m`).
- Buried rigid impermeable circular pipe parallel to `y`-axis: radius `R = 0.05 m` (`D = 0.10 m`), center `(xc, zc)` from `cases_manifest.json`.
- Pipe-wall circumferential angle convention (Sun 2019 / Zhu 2024 Fig. 14–15a):
  `x(theta) = xc - R * cos(theta)`, `z(theta) = zc + R * sin(theta)` (`0 deg` = upstream face, `90 deg` = crown, `180 deg` = downstream face, `270 deg` = invert).

## 2. Boundary Conditions (True Physical Wave-Flume Walls)
- **Mudline (`z = Hs`)**:
  - Prescribed excess pore pressure `p = p_mud(x, y, t)`
  - Total normal traction `t_tot = (0, 0, -p_mud(x, y, t))` (zero effective normal/shear stress at mudline).
- **Bottom (`z = 0`)**: Fixed displacement `u = v = w = 0`, impermeable `n . grad(p) = 0`.
- **Lateral walls (`x = +/- Lx/2`)**: **Normal roller** `u = 0` (`v, w` free!), impermeable `n . grad(p) = 0`.
- **Lateral walls (`y = +/- Ly/2`)**: **Normal roller** `v = 0` (`u, w` free!), impermeable `n . grad(p) = 0`.
- **Pipe wall (`(x-xc)^2 + (z-zc)^2 = R^2`)**: Rigid fixed `u = v = w = 0`, impermeable `n . grad(p) = 0`.

## 3. Material & Governing Equations
- Heterogeneous hydraulic conductivity: import `log10k_*.txt` via COMSOL `Interpolation` (`struct="grid"`, `interp="linear"`, `extrap="const"`) and define `Kfield = 10^(log10k_grid(x, y, z)) [m/s]`.
- **Frequency-Domain Cases (`Sun2019_Test10`, `Trench3D_ID_Oblique`, `Trench3D_HardOOD_Oblique`)**:
  - Time factor `exp(+i * omega * t)`, `P0 = p0_pa [Pa]`, `p_mud(x, y) = P0 * exp(-i * (kx * x + ky * y))`.
  - Quasistatic isotropic poroelasticity (`G = 1e7 Pa`, `nu = 0.32`, `alphaB = 1`, `storage = 1.0112e-7 Pa^-1`, `rho_w = 1000 kg/m^3`, `g0 = 9.81 m/s^2`).
  - **COMSOL 6.4.0.293 note**: Native `PoroelasticCoupling` is active in a `Stationary` study while setting Darcy's `EquationForm` to `Frequency` (`freq0 = 1/T`) plus a Darcy `MassSource` `Qm = -rho_w * i * 2*pi*freq0 * alphaB * solid.evol` (giving `i*omega*(S*p + alphaB*div(u))` and total stress `sigma' - alphaB*p*I`).
  - Export normalized fields: `q = p / P0`, `(u_tilde, v_tilde, w_tilde) = (G0 / P0) * (u, v, w)` [m].
- **Time-Domain Case (`Sumer2006_Trench3D_Time`, 24 steps = 3 wave cycles, `t in [0, 3*T]`, `dt = T/8`)**:
  - Real physical SI parameters from `cases_manifest.json`: `G0 = 3.0e6 Pa`, `nu = 0.32`, `storage = 2.0e-7 Pa^-1`, `P0 = p0_pa [Pa]`.
  - Smoothly ramped oblique wave mudline pressure:
    `ramp(t) = 0.5 * (1 - cos(pi * min(1, t / T)))`
    `p_mud(x, y, t) = P0 * ramp(t) * sin(omega * t - kx * x - ky * y)`.
  - Explicit overburden effective vertical stress: `sig_v0(z) = max(9500 [N/m^3] * (Hs - z), 250 [Pa])`.
  - Native COMSOL 6.4 `TimeDependent` Poroelasticity (`SolidMechanics` quasistatic + `PorousMediaFlowDarcy` transient + `PoroelasticCoupling`) coupled with a `DomainODE` (`dode`) for residual liquefaction ratio `r_u(x, y, z, t)` (`r_u(0) = 0`):
    - Degraded shear modulus `G_eff = G0 * (1 - 0.70 * min(max(r_u, 0), 0.75))`, `E_eff = 2 * G_eff * (1 + nu)`
    - 3D J2 deviatoric effective shear stress `tau_eq = solid.mises / sqrt(3)` [Pa] (Wait: verify `solid.mises = sqrt(3 * J2)`, so `sqrt(J2) = solid.mises / sqrt(3)` identically!)
    - `CSR = tau_eq / sig_v0(z)`
    - `dr_u/dt = (0.65 / T) * (CSR^2 / (0.08 + CSR^2)) * max(0.75 - r_u, 0)`
    - Cyclic pore-pressure generation mass source in Darcy: `Qm_liq = rho_w * storage * min(sig_v0 * (dr_u/dt), 0.35 * P0 / dt)` [kg/(m^3*s)] (matching exact `S * dp_g / dt`!).
  - Evaluate and export at `t_k = k * dt` for `k = 0..24` (25 frames).
