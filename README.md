<p align="right"><b>🇬🇧 English</b> · <a href="README.es.md">🇪🇸 Español</a></p>
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b2545,50:13315c,100:1d7874&height=220&section=header&text=SegSlope&fontSize=60&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=From%20spectra%20to%20slopes%2C%20components%20and%20inference&descAlignY=58&descSize=18" width="100%" alt="SegSlope"/>
</p>

<p align="center">
  <b>Author: <a href="https://github.com/jf-floresriera">Jesús Enrique Flores-Riera</a></b> · Universidad Nacional de Colombia · <a href="https://orcid.org/0000-0002-8167-4212">ORCID</a>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3200&pause=900&color=1D7874&center=true&vCenter=true&width=780&lines=2151+wavelengths+%E2%86%92+38+slopes+%E2%86%92+3+components;Optimal+partition+by+dynamic+programming;Simultaneous+Bayesian-bootstrap+credible+band;C%2B%2B17+with+no+external+dependencies" alt="2151 wavelengths → 38 slopes → 3 components"/>
</p>

<p align="center">
  <a href="https://github.com/jf-floresriera/SegSlope/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jf-floresriera/SegSlope/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"/></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-0b2545?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17"/>
  <img src="https://img.shields.io/badge/dependencies-0-1d7874?style=for-the-badge" alt="0 dependencies"/>
  <img src="https://img.shields.io/badge/Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-13315c?style=for-the-badge" alt="Linux, macOS, Windows"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2a9d8f?style=for-the-badge" alt="MIT"/></a>
</p>

<p align="center">
  <a href="#idea">Idea</a> · <a href="#motion">In motion</a> · <a href="#build">Build</a> · <a href="#usage">Usage</a> · <a href="#example">Example</a> · <a href="#python">Python</a> · <a href="#cite">Cite</a>
</p>

---

<a id="idea"></a>

## 💡 Idea

A leaf spectrum has thousands of correlated wavelengths, but an experiment has a few dozen plants. SegSlope describes the **shape** of the spectrum with a few slopes and then analyzes the experimental design on them.

```mermaid
flowchart LR
    A["Spectra<br/>n plants × G wavelengths"] --> B["Segments<br/>credible band + dynamic programming"] --> C["Slopes<br/>one per segment and plant"] --> D["Components<br/>PCA + parallel analysis"] --> E["Inference<br/>PERMANOVA, PERMDISP"]
```

1. **Segmentation**: exact minimum-segment piecewise-linear partition of the mean spectrum, inside a simultaneous Bayesian-bootstrap credible band.
2. **Slopes and PCA**: one slope per segment and experimental unit, standardized and reduced by PCA with parallel analysis and loading stability.
3. **Inference**: two-way PERMANOVA with restricted permutations, PERMDISP, canonical analysis, Mardia and Box M diagnostics.
4. **Validation**: repeated stratified cross-validation with every step repeated inside each training set.

Results depend on the seed, not on the number of threads.

<a id="motion"></a>

## 🎬 In motion

Drawn from the output of SegSlope on the [example data](#example).

### 1. From spectrum to slopes

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/segmentation.png"/>
    <img src="docs/img/segmentation.gif" width="88%" alt="The mean spectrum is divided into linear segments and each one gives a slope"/>
  </picture>
  <br><sub>Each segment is a line that stays inside the credible band of the mean spectrum (top). Its slope is the new variable (bottom). <a href="docs/img/segmentation.png">Still image</a></sub>
</p>

### 2. From slopes to components

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/scores.png"/>
    <img src="docs/img/scores.gif" width="70%" alt="Rotating plot of the scores of 48 plants on three components"/>
  </picture>
  <br><sub>48 plants on the three retained components. Plants without nitrogen (orange) separate from the rest. <a href="docs/img/scores.png">Still image</a></sub>
</p>

### 3. Permutation test

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/permutation.png"/>
    <img src="docs/img/permutation.gif" width="88%" alt="Null distribution of the pseudo-F as permutations accumulate"/>
  </picture>
  <br><sub>Labels are permuted within the levels of the other factor. The observed value is compared with that distribution. <a href="docs/img/permutation.png">Still image</a></sub>
</p>


<a id="build"></a>

## 🛠️ Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSEGSLOPE_NATIVE=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`SEGSLOPE_NATIVE=ON` uses every instruction of the local processor. Leave it `OFF` for binaries that will run on other machines. It has no effect with Visual Studio.

With Visual Studio, build with `cmake --build build --config Release`; the program is then `build\Release\segslope.exe`.

<a id="usage"></a>

## ⌨️ Usage

### Command line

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

### C++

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

<a id="example"></a>

## 🥔 Example

Leaf spectra (350–2500 nm) of 48 diploid potato plants: 4 nitrogen doses × 2 water regimes × 6 replicates. The data are in [Modeling_SpectralSignatures](https://github.com/JorgeJola/Modeling_SpectralSignatures); save the sheet as CSV to use it here.

```bash
./build/segslope data.csv --out results --draws 100000 --cv
```

| Result | Value |
|---|---|
| Segments | 39 (38 linear) |
| Components retained | 3 (57.0%, 17.4% and 10.2% of the slope variance) |
| PERMANOVA, nitrogen | pseudo-F = 16.77, R² = 0.507, p = 0.0001 |
| PERMANOVA, water | pseudo-F = 5.21, R² = 0.053, p = 0.0042 |
| PERMANOVA, interaction | pseudo-F = 1.22, R² = 0.037, p = 0.2857 |
| Time, everything included | 6.5 s on two cores |

To redraw the animations: `python docs/make_animations.py data.csv results`.

<a id="python"></a>

## 🐍 Python analysis

The folder [`analysis`](analysis) has the Python scripts of the original analysis and the steps to run them.

```text
include/, src/    C++ library
apps/             command-line program
tests/            unit tests
analysis/         Python scripts
docs/             animations and the script that draws them
```

<a id="limits"></a>

## ⚠️ Limits of version 0.1

- PERMANOVA requires a balanced two-factor design with replication; other designs are rejected.
- The restricted test of a main effect is exact when the factor has no effect at any level of the other factor. The interaction test is approximate.

<a id="cite"></a>

## 📌 Cite

> Flores-Riera, J. E. (2026). *SegSlope: feature extraction from spectra by optimal segmented regression* (version 0.1.0) [Software]. https://github.com/jf-floresriera/SegSlope

See [`CITATION.cff`](CITATION.cff). License: [MIT](LICENSE).
