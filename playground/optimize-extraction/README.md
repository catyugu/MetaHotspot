# BCI extraction cost experiment

Compare block residual greedy enrichment with statistical compression of residuals across HTC/frequency conditions. This is a playground experiment, not the production EROM extractor.

From the repository root (CMake 3.26+, C++20):

```sh
cmake -S playground -B build-playground -DCMAKE_BUILD_TYPE=Release -DMHS_BUILD_C_API=ON -DMHS_BUILD_EROM=ON
cmake --build build-playground --config Release --target optimize-extraction --parallel
OMP_NUM_THREADS=1 build-playground/optimize-extraction/optimize-extraction 71 64 40 > result.csv
```

For a multi-config generator, the executable is under `build-playground/optimize-extraction/Release/`; on Windows set `$env:OMP_NUM_THREADS = '1'` in PowerShell and run `optimize-extraction.exe` there. Positional arguments are seed, maximum rank (a multiple of eight), die conductivity in W/(m K), and matching-point tolerance; defaults are 71, 64, 40, 1e-3. Run seeds 71, 72, 73 and conductivity 400 for the higher-contrast case. No extra dependencies or Python are required.

## Protocol

- 60 x 60 x 34 Cartesian grid (122,400 cells), 0.2 mm spacing, constant 10 W/(m K) bulk, two die heat sources and six Robin faces. HTC varies independently over [100, 10000] W/(m^2 K).
- `A(h,s) = K0 + sum_j g(h_j) D_j + s M`, with `g(h) = dx^2 / (1/h + dx/20)`. Assemble through the public MetaHotspot C API, verify the parametrization against two independent SDK assemblies, then use the exact matrices for all Galerkin projections. Eight unit-load channels (two die powers and six uniform face loads) are identical for all methods.
- 32 digitally shifted Sobol HTC candidates and four boundary cases at every matching shift. The native EROM global spectrum routine derives positive Zolotarev matching shifts from the lower-HTC and upper-HTC operators and the matching tolerance; zero is added for steady state. The independent holdout uses 16 separately shifted joint HTC/shift points and four stress cases (zero, estimated spectral endpoints and geometric midpoint). Positive holdout shifts span the estimated global spectral interval logarithmically; this is a steady/resolvent experiment, not a time-domain transient or full continuous-domain guarantee. The C++ digital shift and CountSketch are deterministic but differ from the prior Python experiment's scramble and RNG.
- All methods start with the same eight responses at the central HTC and zero shift. All full-order solves use the same native AMG tolerance (1e-9) and four-entry FIFO setup cache. No truncated AMG or low-fidelity correction is included in this comparison.

| Method | Enrichment |
| --- | --- |
| `block_greedy` | Select the candidate with largest normalized CountSketch residual; solve its full residual block (up to eight directions). |
| `single_pca` | Select using an approximate dual energy metric and port whitening; compress only that condition's residuals into up to four directions, then solve at the selected matching shift with central HTC. |
| `cross_pca` | Same as `single_pca`, but take leading right singular directions of the concatenated whitened residual sketches from all candidate conditions at the selected matching shift. Recover only the selected full-order residual combinations. |

The two PCA methods share the same spectral weighting and reference solve policy, isolating the effect of cross-condition compression. A separable lower-envelope operator supplies the low spectral modes; CountSketch approximates the remaining Euclidean residual norm. This metric is only used for selection, not as an error certificate. Matching-point tolerance controls the spectral grid, not a guaranteed output error. The same four-entry FIFO cache applies to all methods; the reference hierarchy may be rebuilt when a matching shift is revisited. All accepted basis vectors are reorthogonalized and projected against the original parameterized operators.

## Output

CSV on stdout records each rank checkpoint, training seconds (excluding shared assembly, global spectrum calculation and holdout solves), shared spectral preprocessing seconds, spectral endpoints, positive matching-point count and matching tolerance, AMG setup/solve counts and iterations, setup/solve seconds, and maximum absolute errors in K over the common holdout set. `point_K` uses six internal observations; `source_K` and `face_K` use averaged temperatures. `steady_point_K` restricts to zero shift. Errors are worst-sign combinations over a symmetric input box with 4 W per die and 5 K ambient variation per face, not relative errors for independent facets. This box also bounds nonnegative power excitations in the stated ranges.

Use the rank sweep to compare costs at a common sampled error tolerance as well as equal ranks. The test set must not be used to select or adapt the basis. Holdout response solves are shared by all methods; CSV files and other generated results should stay out of version control.
