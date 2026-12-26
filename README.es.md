<p align="right"><a href="README.md">🇬🇧 English</a> · <b>🇪🇸 Español</b></p>
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b2545,50:13315c,100:1d7874&height=220&section=header&text=SegSlope&fontSize=60&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Del%20espectro%20a%20pendientes%2C%20componentes%20e%20inferencia&descAlignY=58&descSize=18" width="100%" alt="SegSlope"/>
</p>

<p align="center">
  <b>Autor: <a href="https://github.com/jf-floresriera">Jesús Enrique Flores-Riera</a></b> · Universidad Nacional de Colombia · <a href="https://orcid.org/0000-0002-8167-4212">ORCID</a>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3200&pause=900&color=1D7874&center=true&vCenter=true&width=780&lines=2151+longitudes+de+onda+%E2%86%92+38+pendientes+%E2%86%92+3+componentes;Partici%C3%B3n+%C3%B3ptima+con+programaci%C3%B3n+din%C3%A1mica;Banda+cre%C3%ADble+simult%C3%A1nea+por+bootstrap+bayesiano;C%2B%2B17+sin+dependencias+externas" alt="2151 longitudes de onda → 38 pendientes → 3 componentes"/>
</p>

<p align="center">
  <a href="https://github.com/jf-floresriera/SegSlope/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jf-floresriera/SegSlope/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"/></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-0b2545?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17"/>
  <img src="https://img.shields.io/badge/dependencias-0-1d7874?style=for-the-badge" alt="0 dependencias"/>
  <img src="https://img.shields.io/badge/Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-13315c?style=for-the-badge" alt="Linux, macOS, Windows"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licencia-MIT-2a9d8f?style=for-the-badge" alt="MIT"/></a>
</p>

<p align="center">
  <a href="#idea">Idea</a> · <a href="#movimiento">En movimiento</a> · <a href="#compilar">Compilar</a> · <a href="#uso">Uso</a> · <a href="#ejemplo">Ejemplo</a> · <a href="#python">Python</a> · <a href="#citar">Citar</a>
</p>

---

<a id="idea"></a>

## 💡 Idea

El espectro de una hoja tiene miles de longitudes de onda correlacionadas, pero un experimento tiene unas pocas decenas de plantas. SegSlope describe la **forma** del espectro con unas pocas pendientes y analiza sobre ellas el diseño experimental.

```mermaid
flowchart LR
    A["Espectros<br/>n plantas × G longitudes de onda"] --> B["Segmentos<br/>banda creíble + programación dinámica"] --> C["Pendientes<br/>una por segmento y planta"] --> D["Componentes<br/>PCA + análisis paralelo"] --> E["Inferencia<br/>PERMANOVA, PERMDISP"]
```

1. **Segmentación**: partición lineal por tramos exacta, con el mínimo de segmentos, del espectro medio dentro de una banda creíble simultánea (bootstrap bayesiano).
2. **Pendientes y PCA**: una pendiente por segmento y unidad experimental, estandarizada y reducida con PCA, análisis paralelo y estabilidad de las cargas.
3. **Inferencia**: PERMANOVA de dos vías con permutaciones restringidas, PERMDISP, análisis canónico y diagnósticos de Mardia y Box M.
4. **Validación**: validación cruzada estratificada y repetida, con todos los pasos dentro de cada conjunto de entrenamiento.

Los resultados dependen de la semilla, no del número de hilos.

<a id="movimiento"></a>

## 🎬 En movimiento

Dibujado con la salida de SegSlope sobre los [datos de ejemplo](#ejemplo).

### 1. Del espectro a las pendientes

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/segmentation.png"/>
    <img src="docs/img/segmentation.gif" width="88%" alt="El espectro medio se divide en segmentos lineales y cada uno da una pendiente"/>
  </picture>
  <br><sub>Cada segmento es una recta que se mantiene dentro de la banda creíble del espectro medio (arriba). Su pendiente es la nueva variable (abajo). <a href="docs/img/segmentation.png">Ver imagen fija</a></sub>
</p>

### 2. De las pendientes a los componentes

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/scores.png"/>
    <img src="docs/img/scores.gif" width="70%" alt="Gráfico giratorio de los puntajes de 48 plantas en tres componentes"/>
  </picture>
  <br><sub>48 plantas en los tres componentes retenidos. Las plantas sin nitrógeno (naranja) se separan del resto. <a href="docs/img/scores.png">Ver imagen fija</a></sub>
</p>

### 3. Prueba de permutación

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/img/permutation.png"/>
    <img src="docs/img/permutation.gif" width="88%" alt="Distribución nula del pseudo-F a medida que se acumulan permutaciones"/>
  </picture>
  <br><sub>Las etiquetas se permutan dentro de los niveles del otro factor. El valor observado se compara con esa distribución. <a href="docs/img/permutation.png">Ver imagen fija</a></sub>
</p>


<a id="compilar"></a>

## 🛠️ Compilar

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSEGSLOPE_NATIVE=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`SEGSLOPE_NATIVE=ON` usa todas las instrucciones del procesador local. Déjalo en `OFF` si el programa va a correr en otras máquinas. No tiene efecto con Visual Studio.

Con Visual Studio, compila con `cmake --build build --config Release`; el programa queda en `build\Release\segslope.exe`.

<a id="uso"></a>

## ⌨️ Uso

### Línea de comandos

```bash
./build/segslope data.csv --out results --draws 100000 --cv
```

El CSV tiene el factor A, el factor B y luego una columna por longitud de onda, con las longitudes de onda como encabezado numérico.
`--cv` necesita además que el factor A sea numérico (dosis) y que el factor B tenga dos niveles.
Salida: `segments.csv`, `slopes.csv`, `scores.csv`. Las pendientes son por unidad de longitud de onda (multiplica por 100 para «por 100 nm»).

| Opción | Valor inicial | Significado |
|---|---|---|
| `--draws` | 4000 | muestras del bootstrap bayesiano para la banda |
| `--level` | 0.95 | nivel de credibilidad de la banda |
| `--min-len`, `--max-len` | 10, 400 | longitudes de onda por segmento |
| `--seed` | 2026 | semilla aleatoria |
| `--threads` | todos los núcleos | no cambia los resultados |

La partición puede variar con cambios pequeños en la constante de la banda. Para un análisis final usa muchas muestras (100000 o más) e informa la semilla.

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

<a id="ejemplo"></a>

## 🥔 Ejemplo

Espectros foliares (350–2500 nm) de 48 plantas de papa diploide: 4 dosis de nitrógeno × 2 regímenes hídricos × 6 repeticiones. Los datos están en [Modeling_SpectralSignatures](https://github.com/JorgeJola/Modeling_SpectralSignatures); guarda la hoja como CSV para usarla aquí.

```bash
./build/segslope data.csv --out results --draws 100000 --cv
```

| Resultado | Valor |
|---|---|
| Segmentos | 39 (38 lineales) |
| Componentes retenidos | 3 (57,0 %, 17,4 % y 10,2 % de la varianza de las pendientes) |
| PERMANOVA, nitrógeno | pseudo-F = 16,77; R² = 0,507; p = 0,0001 |
| PERMANOVA, agua | pseudo-F = 5,21; R² = 0,053; p = 0,0042 |
| PERMANOVA, interacción | pseudo-F = 1,22; R² = 0,037; p = 0,2857 |
| Tiempo, todo incluido | 6,5 s en dos núcleos |

Para volver a dibujar las animaciones: `python docs/make_animations.py data.csv results`.

<a id="python"></a>

## 🐍 Análisis en Python

La carpeta [`analysis`](analysis) tiene los scripts en Python del análisis original y los pasos para correrlos.

```text
include/, src/    librería en C++
apps/             programa de línea de comandos
tests/            pruebas unitarias
analysis/         scripts en Python
docs/             animaciones y el script que las dibuja
```

<a id="limites"></a>

## ⚠️ Límites de la versión 0.1

- La PERMANOVA requiere un diseño balanceado de dos factores con repeticiones; rechaza otros diseños.
- La prueba restringida de un efecto principal es exacta cuando el factor no tiene efecto en ningún nivel del otro. La prueba de la interacción es aproximada.

<a id="citar"></a>

## 📌 Citar

> Flores-Riera, J. E. (2026). *SegSlope: feature extraction from spectra by optimal segmented regression* (versión 0.1.0) [Software]. https://github.com/jf-floresriera/SegSlope

Ver [`CITATION.cff`](CITATION.cff). Licencia: [MIT](LICENSE).
