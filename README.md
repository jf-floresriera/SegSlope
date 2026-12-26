# SegSlope

Fast C++17 library for extracting features from spectra measured in designed experiments:

1. **Segmentation**: exact minimum-segment piecewise-linear partition of the mean spectrum, inside a simultaneous Bayesian-bootstrap credible band.
2. **Slopes and PCA**: one slope per segment and experimental unit, standardized and reduced by PCA with parallel analysis and loading stability.
3. **Inference**: two-way PERMANOVA with restricted permutations, PERMDISP, canonical analysis, Mardia and Box M diagnostics.
4. **Validation**: repeated stratified cross-validation with every step repeated inside each training set.

No external dependencies. Results depend on the seed, not on the number of threads.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSEGSLOPE_NATIVE=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`SEGSLOPE_NATIVE=ON` uses every instruction of the local processor. Leave it `OFF` for binaries that will run on other machines. It has no effect with Visual Studio.

With Visual Studio, build with `cmake --build build --config Release`; the program is then `build\Release\segslope.exe`.

## Command line

```bash
./build/segslope data.csv --out results --draws 100000 --cv
```

The CSV has factor A, factor B and then one column per wavelength, with the wavelengths as a numeric header.
`--cv` also needs factor A to be numeric (dose) and factor B to have two levels.
Output: `segments.csv`, `slopes.csv`, `scores.csv`. Slopes are per unit of wavelength (multiply by 100 for "per 100 nm").

| Option | Default | Meaning |
|---|---|---|
| `--draws` | 4000 | Bayesian-bootstrap draws for the band |
| `--level` | 0.95 | credibility level of the band |
| `--min-len`, `--max-len` | 10, 400 | wavelengths per segment |
| `--seed` | 2026 | random seed |
| `--threads` | all cores | does not change results |

The partition can change with small changes in the band constant. Use many draws (100000 or more) for a final analysis and report the seed.

## C++

```cpp
#include <segslope/segslope.hpp>
using namespace segslope;

Band band     = credible_band(S, 100000);
auto segments = segment_curve(wavelength, band.mean, band.tau);
Matrix slopes = segment_slopes(S, wavelength, segments);
Pca fit       = pca(slopes);
auto pa       = parallel_analysis(slopes, fit);
Matrix scores = fit.transform(slopes, pa.retained);
Permanova res = permanova(scores, design);
```

## Python analysis

The folder [`analysis`](analysis) has the Python scripts of the original analysis and the steps to run them.

## Citation

See [`CITATION.cff`](CITATION.cff), or use "Cite this repository" on GitHub.

## Limits of version 0.1

- PERMANOVA requires a balanced two-factor design with replication; other designs are rejected.
- The restricted test of a main effect is exact when the factor has no effect at any level of the other factor. The interaction test is approximate.
