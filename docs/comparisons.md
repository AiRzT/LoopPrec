# LoopPrec comparison experiments

Run commands from the repository root unless a block changes directory. Use a fresh working copy for numerical reruns. The scripts write generated fields and some tables beside their inputs.

## Reproduce the reported comparisons on a CPU

```sh
python -B noem_replay/check_tables.py
python -B hints_comparison/analyze.py matched
```

The first command uses only the Python standard library and reads recorded results. It prints the six scalar field comparisons, the 100-hole first-load and repeated-load timings, the counts for 36 perturbed Biot systems and the two DeepONet timing ratios. The second command uses NumPy and pandas and rewrites the summary CSVs using the 48 individual matched-case CSVs. The medians use three repetitions per field at the base resolution and one at the refined resolution. These are reductions of recorded runs. New GPU timings will vary.

## Biot controls and transfer tests

See [the core workflow](core.md) and [large-scale runs](scale.md) for the solver inputs and CUDA build. The HINTS-style model here is our Biot adaptation. It uses the same training and validation splits as LoopPrec. The included tensor weights support inference. To regenerate the models, first generate the training arrays in `reproduction/inputs` and `reproduction/rebuilt_targets`, then run `python hints_comparison/don.py` and `python hints_comparison/matched.py train`. Retain the validation inputs for testing.

```sh
python ablation_4/biot/references.py
python hints_comparison/matched.py 1
python hints_comparison/matched.py 2
python hints_comparison/verify.py --folder matched
python hints_comparison/analyze.py matched
python hints_comparison/directions.py
```

The reference generator skips existing direct solutions in `ablation_4/biot/refs`. The 24 numbered references correspond to the held-out harmonic systems. The three named references use the COMSOL benchmark configurations. For the DeepONet time ratio compare `lower_don` with `hybrid_loop` at scale 1 and with `mg_loop` at scale 2.

The perturbation test uses a Windows x64 CUDA build, MSVC and the same operator dependencies as `ncs_evidence/scale`. Set the CUDA architecture in the build script to your device if needed. For a separate training run use `python biot_retrain/train.py --folder new_weights`. Evaluation loads `biot_retrain/weights` by default.

```powershell
.\biot_stress\ops\build_win.cmd
python biot_retrain/run.py main
python biot_retrain/run.py repeat --rep 2 --methods slow schur contract fixed_schur bottom bottom_j12 gmg
python biot_retrain/cap_check.py
```

New results appear under `biot_retrain/data`. The paper rows are in `biot_retrain/records`. At the strict tolerance, both CPU-checked residuals must be at most 1e-8. The one-second budget includes grid construction, setup and iteration. The method identifiers in table order are `bottom`, `slow`, `schur`, `fixed_schur`, `bottom_j12` and `gmg`.

## Nonlinear 64-period trajectory

The initial material realization, probes and parameters are provided in `nonlinear_3d/native`. Each GPU run writes all steps to a separate directory. Run the methods sequentially.

```sh
python nonlinear_3d/run.py primary --methods base loop gmg
python nonlinear_3d/run.py repeat --methods gmg loop base
python nonlinear_3d/run.py coarser --methods gmg --grid 24 6 12
python nonlinear_3d/run.py refined --methods gmg --grid 40 12 20
python nonlinear_3d/run.py halfdt --methods gmg --steps 2048 --spw 32
python nonlinear_3d/cpu_check.py nonlinear_3d/primary
```

The independent FE runs require licensed COMSOL Multiphysics 6.4 with the solid mechanics, Darcy and poroelasticity interfaces. On Windows, set `COMSOL_BIN` to the directory containing `comsolcompile.exe` and `comsolbatch.exe` if outside the default installation. Allow at least 20 GB for solver outputs.

```sh
cd nonlinear_3d/native
python launch.py fine f --np 7 --build
python launch.py middle m --np 4
python launch.py coarse c --np 3
python launch.py finer x --np 8
python launch.py finest xx --np 8
python launch.py middle32 m --np 5 --steps 2048 --spw 32
python launch.py fine32 f --np 6 --steps 2048 --spw 32
python averages.py --build coarse middle fine finer middle32
python averages.py fine32
python averages.py finest
python verify.py
cd ../..
python nonlinear_3d/compare.py primary repeat coarser refined halfdt
```

The last spatial refinement in `pairs.csv` changed pooled displacement and pressure by 0.653% and 0.648%. The local damage change of 8.058% exceeded the 5% criterion. See `volume.csv` for the separate volume-averaged series.

## Scalar heat and Darcy cases

The scalar smoother is trained independently of the Biot networks. These runs require the [NOEM implementation by Ouyang et al.](https://github.com/lu-group/noem/tree/35d69741627427e96e37d18e506ef420e25e4be1) and [published source data](https://www.nature.com/articles/s43588-026-00974-2#data-availability). Retrieve the upstream files under their respective terms. This repository includes our evaluation code and numerical summaries. The upstream implementation, its weights and source spreadsheets are obtained separately.

```sh
git -c core.autocrlf=false clone https://github.com/lu-group/noem.git ncs_paper_compare/noem/upstream
git -C ncs_paper_compare/noem/upstream -c core.autocrlf=false checkout 35d69741627427e96e37d18e506ef420e25e4be1
python ncs_paper_compare/noem/published/fetch.py
python ncs_paper_compare/noem/published/audit.py
```

If downloading manually, place the source files for Figs. 3 through 7 under `ncs_paper_compare/noem/published` as `fig3.xlsx` through `fig7.xlsx`. Reference hashes are in `noem_replay/archives.json`. Along with PyTorch, NumPy and SciPy, install Gmsh 4.15.2 with its native library, numba, threadpoolctl, matplotlib, requests and openpyxl. Use a CUDA-enabled PyTorch installation for retraining. The original CPU measurements used a single numerical-library thread.

```sh
python ncs_paper_compare/noem/heat_bench.py
python ncs_paper_compare/noem/heat_validate.py
cd noem_replay/heat
python sweep.py 1 3 10
python panels.py
python mesh.py
python retrain/data.py
python retrain/train.py plain hc
python retrain/evaluate.py hc panels 10
cd ../..
python noem_replay/darcy/inputs.py
python noem_replay/darcy/flux.py
python noem_replay/darcy/refinement.py
python noem_replay/darcy/nonlinear_audit.py
python noem_replay/darcy/generate.py
python noem_replay/darcy/train.py
python noem_replay/darcy/train.py --centered --epochs 2000
python noem_replay/darcy/replay.py
python noem_replay/loopsolve.py 6b 6e heat_100
python noem_replay/panelloop.py
python noem_replay/loopbatch.py 10
python noem_replay/native/plate.py
python noem_replay/native/plate.py heat_100_graded
python noem_replay/native/flow.py b e
python noem_replay/summarize.py
```

The scalar weights in `noem_replay/loop/shared.npz` can be regenerated with `python noem_replay/looptrain.py`. The two plate invocations and the flow invocation need the COMSOL installation above. Recomputed summaries go to `noem_replay/recomputed`. The 100-hole test uses the first sample for the field comparison and 20 boundary samples for the separate repeated-load timing. In the flow tests the central 400 cells carry the material law.

For the historical Fig. 6e replay, save the [Zenodo source archive](https://doi.org/10.5281/zenodo.18678157) as `noem_replay/zenodo_18678157.zip`. Check the SHA-256 against `archives.json` first. After the Darcy and COMSOL steps, run the following in separate processes.

```sh
python noem_replay/darcy/zenodo/vintage.py zenodo
python noem_replay/darcy/zenodo/vintage.py github
python noem_replay/darcy/zenodo/compare.py
```

The archived selection rule for the original Fig. 6e labels 255 nonlinear cells. Keep that historical comparison separate from the 400-cell COMSOL comparison.
