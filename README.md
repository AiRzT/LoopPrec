# LoopPrec

Reproduction code for *LoopPrec, a reusable neural preconditioner for three-dimensional Biot systems under wave loading* (manuscript v1.6).

LoopPrec proposes joint displacement and pore pressure corrections for a matrix-free material point solver. Flexible GMRES combines these directions. The repository includes frozen checkpoints, benchmark inputs, training and solution scripts, finite element comparisons, and numerical data for the figures.

## Check the reported numbers

These commands read the archived records using the Python standard library. They require neither a GPU nor COMSOL.

```sh
git clone https://github.com/AiRzT/LoopPrec.git
cd LoopPrec
python verify_results.py
python noem_replay/check_tables.py
```

| Measurement | Expected output | Source |
| --- | ---: | --- |
| LoopPrec with branch recovery, two GPUs | 259.86 s | [Dual-GPU runs](ncs_dual/results/comparison.csv) |
| Block-Schur AMG, two GPUs | 504.24 s | [Dual-GPU runs](ncs_dual/results/comparison.csv) |
| Volume-weighted displacement and pressure differences from fine H8 | 0.3483%, 0.8217% | [Independent FEM](fem_100m/verified/comparison.json) |
| Complex pipe force difference from COMSOL P2/P2 | 5.2431% | [Native model](comsol_id_native/comparison.json) |

The **48.5% time reduction** covers grid construction, setup and iteration for one harmonic system with 103,050,746 free complex unknowns. Both solvers met a relative tolerance of 1e-8 in each block on two RTX 5090 GPUs. AMG spent less time in iteration alone. The separate spatial comparison uses a tighter LoopPrec tolerance of 1e-10. The H8 model has 105,094,142 free complex unknowns. The fine quadratic COMSOL model has 412,864 degrees of freedom.

`verify_results.py` sums the recorded times, checks the archived volume norms and recomputes the force difference from complex force components. For fresh solves see [large-scale reproduction](docs/scale.md).

## Run a small 3D solve

Use a clean Python 3.12 environment. For GPU runs, install a compatible CUDA-enabled PyTorch build first.

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m realistic_3d frequency --case sun --device cpu --output sun.npz
python -m realistic_3d time --steps 1 --device cpu --output first_step.npz
```

The Sun example gives a `20 × 12 × 40` complex pressure field in `(z, y, x)` order and a peak amplitude near 428.06 Pa. The transient example returns two frames including the initial state. See [the core solver guide](docs/core.md) for field units, training, the 40 held-out cases and the native COMSOL suite.

## Regenerate the numerical figures

```sh
python -m pip install -r requirements-plot.txt
python reproduce.py
```

The 12 plotting programs use saved fields and require only NumPy, SciPy and Matplotlib. They write 26 PDFs to `manuscript/figures/` plus a ten-page atlas of 40 direct MPM reference fields. See [figure inputs and validation cases](docs/figures.md) for data sources and rerun commands.

## Experiment guide

| Goal | Instructions |
| --- | --- |
| Train or evaluate the harmonic and transient models, regenerate direct references | [Core solver and checkpoints](docs/core.md) |
| Inspect spatial errors and ablations, rerun flume and centrifuge cases | [Fields and laboratory comparisons](docs/figures.md) |
| Rebuild the two-GPU solver, AMG, independent H8 and native COMSOL baselines | [Large systems and mesh refinement](docs/scale.md) |
| Reproduce the 24-case mechanism study and 45-load reuse test | [Controlled runs](docs/scale.md) |
| Compare with HINTS-style and NOEM baselines, rerun the nonlinear 64-wave study | [Comparison experiments](docs/comparisons.md) |

Some historical file names use `Looped` for LoopPrec and `LBR` for branch recovery. The scalar heat and Darcy tests use a separately trained network. The Biot weights apply to the Biot experiments.

## Data and software

Large raw solution vectors, proprietary solvers, external source workbooks and third-party model repositories are excluded. The guides describe how to generate or obtain them. Rerunning native finite element studies requires a licensed COMSOL Multiphysics 6.4 installation. Use a separate working copy for training and full reruns because some scripts replace result files. The record checks and plotting commands are independent of these full solves.

When citing a run, record the Git commit, solver settings and hardware. The timing records describe individual runs on the stated hardware.
