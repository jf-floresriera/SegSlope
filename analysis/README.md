# Python analysis

Python scripts of the original analysis: optimal segmented regression, slopes, PCA, PERMANOVA and cross-validation. The C++ library in this repository implements the same procedure.

The data are not included. Download `Spectral_signatures.xlsx` from https://github.com/JorgeJola/Modeling_SpectralSignatures and save it in this folder as `data.xlsx`.

```bash
cd analysis
pip install -r requirements.txt
python analysis5.py        # about 5 min; writes res5.json and arr5.npz
python checks5.py          # writes checks5.json
mkdir -p figures
python figure_diagram.py
python figures.py          # writes figures/Figure_*.pdf
```

| File | Content |
|---|---|
| `core.py`, `seglib.py` | data loading, segmentation and helper functions |
| `analysis5.py` | segmentation, slopes, PCA, loading stability, cross-validation |
| `checks5.py` | Mardia, Box's M, PERMANOVA, PERMDISP, canonical analysis |
| `figure_diagram.py`, `figures.py` | figures |
| `original_figures/` | first version of the figure scripts, kept for reference; `figs5.py` also needs a file `F1.png` that is not included |

The number of segments depends on the band constant, which is estimated by Bayesian bootstrap, so it can differ by one or two between runs with different seeds or numbers of draws.
