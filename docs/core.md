# Three-dimensional Biot solver

Run commands from the repository root with Python 3.11 or newer, NumPy, SciPy, PyTorch, Matplotlib and pytest. The CPU examples use the two frozen networks in `realistic_3d/weights/precision_v2.pt`. The full training checkpoint in `realistic_3d/results/realistic_3d_checkpoints.pt` also contains the baseline networks. The keys `looped_f` and `dl_t` identify the harmonic and transient versions of LoopPrec.

## Small CPU runs

```sh
python -B -m pytest tests -q -p no:cacheprovider
python -B -m realistic_3d frequency --case sun --device cpu --output sun.npz
python -B -m realistic_3d frequency --case ood --device cpu --output ood.npz
python -B -m realistic_3d time --steps 1 --device cpu --output first_step.npz
```

The harmonic Sun case returns a complex pressure field with shape `(20,12,40)` in `(z,y,x)` order and a peak pressure near 428.06 Pa. The other harmonic cases are `id` (404-fold conductivity contrast) and `ood` (840-fold). The transient output includes the initial state. Set `--steps 48` for the three-wave trench run with 16 time steps per wave, or use `python -B -m realistic_3d lowperm --steps 224 --device cuda` for the separate low-permeability case.

Convert the dimensionless pressure `q` to pascals by multiplying by `p0_pa`. Multiply each of `u,v,w` by `p0_pa / G0_pa` for displacements in metres. The separate COMSOL output below samples the fields on a 16 × 12 × 32 grid.

## Recreate the held-out comparison

```sh
python -B reproduction/prepare_data.py inputs
python -B reproduction/prepare_data.py targets --split all-heldout
python -B reproduction/prepare_data.py check-inputs
python -B reproduction/rebuild.py --device cuda --out reproduction/fields
python -B reproduction/compare.py --output reproduction/errors.csv
```

The first step regenerates 134 inputs and a CSV of parameters in `reproduction/inputs/`. The second step performs 40 direct MPM solves and writes `reproduction/rebuilt_targets/`. This step needs substantial CPU time and memory. For a single reference, use `--split Freq_ID --case 1` in place of `--split all-heldout`. Existing target files are reused. The next three commands need all 40 references. Use `--device cpu` for inference without CUDA.

| Split | Training | Validation | Held-out ID | Held-out hard OOD |
| --- | ---: | ---: | ---: | ---: |
| Harmonic cases | 56 | 8 | 12 | 12 |
| Harmonic seeds | 9111 | 9212 | 9313 | 9414 |
| Transient cases | 24 | 6 | 8 | 8 |
| Transient seeds | 9511 | 9512 | 9513 | 9614 |

The evaluator compares LoopPrec and the single-pass baseline against each direct solution over active nodes. Displacement combines all three components. Transient errors pool steps 1–48. The CSV reports percent relative L2 errors and differences in percentage points from the original GPU scores in `reproduction/heldout_cuda.json`. Floating-point order and hardware affect the replay, especially the transient single-pass baseline. A previous full replay differed by up to 1.85 percentage points for that baseline.

## Train or rerun ablations

Use a separate working copy for these commands. They write into `realistic_3d/results/` and can replace archived weights and evaluation fields.

```sh
python -B -m realistic_3d.train_realistic_3d
python -B -m realistic_3d.eval_precision_v2_scaling
python -B -m realistic_3d.run_ablation_3d
python -B -m realistic_3d.run_ablation_3d --patch-suite4
```

The training script checks the archived COMSOL audit and uses seed 20261210. It generates direct training labels in memory. To generate the same 94 training and validation targets as individual files for other experiments, run `python -B reproduction/prepare_data.py targets --split all-training-validation` after generating inputs. The 24-step transient training trajectories are shorter than the 48-step evaluation trajectories. The small CPU examples keep using the independently stored inference checkpoint after retraining.

## Native finite element comparison

`realistic_3d/comsol_verification/` contains the frozen case manifest, conductivity grids, common evaluation grid, sampled COMSOL solutions, mesh sensitivity results and the Java model. Check the eight archived inputs with `python -B -m realistic_3d.prepare_comsol_benchmarks`. This command checks the original file hashes and preserves the FE sampling grid. The Java solver uses 8 time steps per wave. Compare its 25 transient frames to every second MPM frame, including the zero initial state.

To regenerate the four cases on three meshes, use a separate working copy with licensed COMSOL Multiphysics 6.4 on Windows. Set `COMSOL_BIN` to the installation directory containing `comsolcompile.exe` and `comsolbatch.exe`. The original postprocessor checks for build 6.4.0.293. The launcher uses a job-local preferences directory for model file I/O and runs with eight processors. Run only trusted Java models with this launcher.

```sh
python -B realistic_3d/comsol_verification/run_suite.py --compile
python -B realistic_3d/comsol_verification/postprocess.py
python -B -m realistic_3d.audit_comsol_3d
```

Postprocessing and the new audit require logs from a complete local batch. The stored `results/comsol_independent_audit.json` records the original comparison. The current audit uses the projected MPM fields in `realistic_mpm_3d_refs.npz` for comparisons on the common grid.

The eight normalized sensor amplitudes in `sun2019_test10_sensors.csv` were digitized from Figure 15(a) in [Zhu et al. (2024)](https://doi.org/10.1016/j.oceaneng.2024.119733), which reports Test 10 from [Sun et al. (2019)](https://doi.org/10.1016/j.oceaneng.2019.01.022). The digitized points do not contain raw time series.
