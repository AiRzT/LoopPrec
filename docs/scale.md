# Large-scale Biot and independent verification

Run commands from the repository root in a fresh working copy. Some reports
rewrite the corresponding CSVs. Names such as `Looped-LBR` in the raw records
refer to LoopPrec with branch recovery. The GPU measurements are individual runs.

## Check the published measurements on a CPU

```sh
python ncs_dual/report.py ncs_dual/results
python ncs_evidence/mechanism/summarize.py
python ncs_evidence/summarize.py
```

The first command checks residuals, dimensions, tolerance and consistency of
the saved runs before rebuilding `comparison.csv` and `speed.json`. Compare the
two rows with two GPUs and `environment=host`. For one right-hand side, grid
construction, setup and iteration took 259.86 s with LoopPrec + LBR and
504.24 s with Schur–AMG. The reduction is 48.5% in total time. The AMG
iteration alone was faster. The other commands audit the correction and
transfer measurements. Each `recorded_trials.json` collects the original
numerical GPU records for one group. When present, fresh individual trial
files take precedence over that collection.

## Solve the 103,050,746-unknown harmonic system

Use Linux with two visible CUDA GPUs, a CUDA-enabled PyTorch, nvcc,
G++ and OpenMP. The timing runs used two RTX 5090 cards, PyTorch
2.9.1+cu128, NumPy 2.1.3, SciPy 1.15.3 and PyAMG 5.3.0. Use Python 3.11+
for the field hashing utilities. The AMG build sampled about 103 GiB of
summed process RSS including shared pages. Its larger GPU allocation peaked
at 28.27 GiB. The single-GPU LoopPrec run peaked at 25.05 GiB.
Allow additional host and disk space for hierarchy caches and full fields.
One dense finest-grid complex128 state occupies about 1.69 GB.

```bash
# Small geometry check on two GPUs
python ncs_dual/run.py 2 --geometry-only --out geometry.json

# Full runs. Use empty output and cache directories.
bash ncs_amg14/replay.sh
AMG_FIELD=cache/s14_-1/field.npy bash ncs_dual/replay.sh
python ncs_dual/report.py replay_dual --reference replay14/comparison.csv
```

The final command selects your new Schur–AMG timing in place of the
historical timing used by default. The two historical single-card rows in
the reference table are labeled `container`. The slab solver checks the full
field against `AMG_FIELD` and independently integrates the residual on the
CPU. The sample check also uses archived subsamples. Set `RUN_SINGLE=0` to
skip the one-card run. GPU reduction order can change the exact field
bytes, iteration counts and times. The compact frequency checkpoint in
`ncs_flume/freq_inputs` stores the same `looped_f` tensors as the joint
checkpoint. The dual driver checks its SHA-256 digest.

The 45-load reuse study uses published periods and wavelengths from
[Yang et al., Table 1](https://doi.org/10.1029/2022JC019158).

```bash
python ncs_flume/yang_solve.py --shape 80 12 40 --out replay_yang
```

The output `runs.csv` contains the timing data. For optional observation
scoring, install openpyxl, run `python ncs_validation/benchmarks/fetch_yang.py`
to fetch [Yang et al. on Zenodo](https://doi.org/10.5281/zenodo.6969773),
then run `python ncs_validation/benchmarks/yang_signals.py` and
`python ncs_flume/yang_score.py --out replay_yang`. The raw workbooks are
external to this repository.

## Generate the tightened field used for spatial comparisons

Use one GPU with sufficient memory. Keep the final `.npy` and its matching
`.json` together in `ncs_lbr/results/polished` when moving between machines.
The postprocessors check the passing solve record and field digest.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
python ncs_lbr/strict.py --out replay_g14 --scales 14 --cases -1 --styles packed --modes lbr --restart 16 --cap 12000 --verify --save-field
python ncs_lbr/precision.py --source replay_g14 --out ncs_lbr/results/polished
python ncs_lbr/verify_field.py
```

This continues the solve to a block tolerance of 1e-10. The timing
study above uses 1e-8. For the other single-GPU resolutions and modes use
`bash ncs_lbr/replay.sh`, which writes its own separate results tree.

## Independent H8 and native COMSOL comparisons

The mesh, GPU integration kernel, independent CPU audit and fixed-point
comparison are in `fem_100m`. The finest mesh has 105,094,142 free complex
unknowns. The original H8 build used Windows, a 24 GB RTX 4090 D, CUDA
12.8, Visual Studio 2022 x64 build tools and PyTorch. The build script
targets sm_89. Change the architecture flag to suit your GPU. Use NumPy
2.x, SciPy, threadpoolctl and Matplotlib for postprocessing.

```powershell
.\fem_100m\build.cmd
python fem_100m/solver.py --level 5 --save-from 3 --tol 1e-8 --out fem_100m/verified
foreach ($l in 3,4,5) {
    python fem_100m/audit.py $l "fem_100m/verified/L$l.npy" --out "fem_100m/verified/audit$l.json" --threads 14
}
python fem_100m/compare_fields.py --fields 3:fem_100m/verified/L3.npy 4:fem_100m/verified/L4.npy 5:fem_100m/verified/L5.npy --out fem_100m/verified/comparison
python fem_100m/convergence.py fem_100m/verified
python fem_100m/figure.py fem_100m/verified
```

The COMSOL study requires a separate licensed installation of COMSOL
Multiphysics 6.4 (the parser checks build 6.4.0.293), Solid Mechanics and
Darcy's Law interfaces, plus psutil. Set `COMSOL_BIN` to the Windows folder
containing `comsolcompile.exe` and `comsolbatch.exe` if installed outside
the default location. The batch job uses its own preferences folder and
enables file access for model inputs and output. Run the crosscheck after
both the H8 and COMSOL calculations.

```powershell
python comsol_id_native/run_native.py --compile n0 n1 n2 p2c p2m p2f
python comsol_id_native/compare.py
python comsol_id_native/crosscheck.py
```

The first three tags use P1/P2 elements and the last three use P2/P2.
The independent H8 volume comparison and the COMSOL pointwise comparison
use different samples. The former gives 0.3483% for displacement and
0.8217% for pressure. The joint pressure-force difference against the
finest P2/P2 solution is 5.2431%. See `fem_100m/verified/comparison.json`
and `comsol_id_native/comparison.json`. Full fields, solver caches, COMSOL
model files and compiled binaries are regenerated locally.

## Mechanism and transfer experiments

The 24 synthetic conductivity draws are in `ncs_validation/holdout/raw`.
These commands recompute the CPU paths and regenerate transfer fields before
auditing them. They use the frozen checkpoints and reference arrays in this
repository. Run them in order in a separate copy to retain the archived tables.

```sh
python ncs_evidence/mechanism/directions.py
python ncs_evidence/mechanism/solve.py
python ncs_evidence/mechanism/extra.py
python ncs_evidence/mechanism/budget.py
python ncs_evidence/mechanism/summarize.py
python ncs_evidence/transfer/transfer.py
python ncs_evidence/transfer/transfer.py --fine
python ncs_evidence/transfer/audit.py
python ncs_evidence/alignment.py biot
python ncs_evidence/alignment.py transfer
```

The Windows GPU sweep uses a separate build and records the numerical
trials with the configuration used for each group.

```powershell
.\ncs_evidence\scale\build_win.cmd
python ncs_evidence/scale/engine.py
python ncs_evidence/scale/run.py --dest runs
python ncs_evidence/scale/run.py --scales 2 --dest runs
python ncs_evidence/scale/run.py --dest placement --scales 3 4 --methods jac bottom bottom_don bottom_same bottom_j3 bottom_j12
python ncs_evidence/scale/run.py --dest confirm --scales 4 --cases 2 14 3 15 --methods jac bottom bottom_don bottom_j12 bottom_j36 bottom6 gmg amg don same loop add
python ncs_evidence/scale/run.py --dest cost --scales 4 --cases 0 12 1 13 2 14 3 15 --rep 2 --methods bottom bottom_j12 bottom_j36
python ncs_evidence/summarize.py
```

