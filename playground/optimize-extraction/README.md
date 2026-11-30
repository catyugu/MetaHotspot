# BCI extraction cost experiment

Compare block residual greedy with single-condition and cross-condition residual compression under a common spectral, solver and stopping protocol. This is a playground experiment, not the production EROM extractor.

From the repository root (CMake 3.26+, C++20):

```sh
cmake -S playground -B build-playground -DCMAKE_BUILD_TYPE=Release -DMHS_BUILD_C_API=ON -DMHS_BUILD_EROM=ON
cmake --build build-playground --config Release --target optimize-extraction --parallel
OMP_NUM_THREADS=1 build-playground/optimize-extraction/optimize-extraction 71 40 1e-3 32 0.1 0.05 0.025 0.01 > result.csv
```

For a multi-config generator, the executable is under `build-playground/optimize-extraction/Release/`; on Windows set `$env:OMP_NUM_THREADS = '1'` in PowerShell and run `optimize-extraction.exe` there. Arguments (with defaults): seed (71), die conductivity in W/(m K) (40), spectral matching tolerance (1e-3), maximum correction RHS solves per shift (32, a positive multiple of eight), output tolerance in K (0.1), and a list of training residual tolerances (0.05, 0.025, 0.01). Each residual tolerance launches a fresh complete extraction for all methods. Run additional seeds and conductivity 400 for higher contrast; increase the correction budget if a shift hits the cap. No extra dependencies or Python are required.

## Common protocol

The model is a 60 x 60 x 34 Cartesian grid (122,400 cells), 0.2 mm spacing, constant 10 W/(m K) bulk, two die heat sources and six Robin faces. HTC varies independently over [100, 10000] W/(m^2 K). `A(h,s) = K0 + sum_j g(h_j) D_j + s M`, with `g(h) = dx^2 / (1/h + dx/20)`. Assemble through the MetaHotspot C API, verify the parametrization against two independent SDK assemblies, and use the exact matrices for all Galerkin projections. Eight identical unit-load channels represent two die powers and six uniform face loads.

The native EROM global spectrum routine generates positive Zolotarev matching shifts from the lower- and upper-HTC operators and the matching tolerance. Every method visits zero first, then every positive matching shift in descending order, without a global rank cutoff. Each shift uses the same 32 digitally shifted Sobol HTC candidates and four stress cases. At zero the three methods start with the same eight central-HTC responses. A single global basis grows across all visited shifts.

At every shift, each method creates exactly one native `ReusableAmg` hierarchy for `A(h_min,s)`, reused for all correction RHSs and HTC combinations until the shift ends. The hierarchy is released before the next shift; there is no cache or eviction. All correction solves use the **actual** `A(h_best,s)` with the same true relative linear residual tolerance (1e-9) and zero initial guess, including the two PCA methods. The reference operator is only the preconditioner. Initial responses use `A(h_center,0)` with the same hierarchy as zero-shift corrections.

For all three methods, let `R_i = B - A_i V Z_i`, where `Z_i` is the Galerkin solution. Compute the same port-whitened, approximate dual-energy residual sketch `Y_i` (CountSketch plus low modes of a separable lower-envelope operator), and choose the condition with largest `||Y_i||_2`. The metric is a selection surrogate, not a certified output error bound. Stop enrichment at a shift when this score is at most the shared residual tolerance or the correction RHS budget is exhausted. Visit the remaining shifts even if an earlier shift hits its budget. Recompute the maximum training score over **all** shifts after the sweep, since the approximate score need not decrease monotonically as the basis grows.

| Method | Correction RHS at the selected condition |
| --- | --- |
| `block_greedy` | All eight port-whitened residual directions from the worst candidate. |
| `single_pca` | Four leading right singular directions of the worst candidate's whitened residual sketch. |
| `cross_pca` | Four leading right singular directions of the concatenation of all candidates' whitened residual sketches at the current shift. |

The selected combinations are reconstructed from affine projected operators; no full residual snapshot matrix is formed. All accepted vectors are reorthogonalized and projected using the same implementation. Block enrichment intentionally uses the full eight-port block rather than a truncated block; the PCA variants use four directions each. Compare actual RHS solves rather than enrichment rounds. Only the direction selection/compression policy differs.

## Independent evaluation and output

All completed sweeps use one shared held-out set: 16 independently digitally shifted joint HTC/shift points and four stress cases. The positive holdout shifts span the estimated global spectral interval logarithmically, independently of the matching grid. FOM references are evaluated once for all runs, grouped by shift, with the same AMG-CG tolerance. The holdout is never consulted during basis construction. This measures steady/resolvent response errors, not time-domain transients or a continuous-domain guarantee.

CSV on stdout records one row per complete sweep: rank, elapsed extraction time (excluding shared model assembly, global spectrum calculation and holdout reference solves), AMG setups, RHS solves and cumulative CG iterations, setup/solve seconds, number of shifts that exhausted their correction budget before meeting the training threshold, final maximum training score, and sampled output errors in K. `point_K` covers six internal observations, `source_K` two heat-source average temperatures, `face_K` six face average temperatures, and `steady_point_K` only zero-shift observations. The errors bound all signs of inputs in a symmetric box (4 W per die, 5 K ambient variation per face). No individual-facet relative accuracy is required. `output_pass` is true exactly when all three output classes meet the requested absolute tolerance.

Compare the RHS solve counts and elapsed times of completed sweeps at a common sampled output tolerance. Do not count a failed row as reaching the tolerance; if no tested threshold passes, report not attained rather than extrapolating. `limited_shifts` and `final_training_score` distinguish training budget exhaustion from holdout accuracy. The residual tolerance sweep is exploratory; do not use the holdout to tune the basis and then claim independent confirmation of the selected configuration. Generated CSV and large results stay out of version control.
