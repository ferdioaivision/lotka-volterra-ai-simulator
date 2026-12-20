# Lotka-Volterra AI Simulator

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![License](https://img.shields.io/badge/License-MIT-green) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lotka-volterra-ai-simulator.streamlit.app/)

Predator-prey population dynamics with the Lotka-Volterra and Rosenzweig-MacArthur equations: numerical integration checked against the classical conserved quantity, one-step and multi-step machine-learning prediction including **SINDy symbolic ODE discovery** evaluated against a persistence baseline and on unseen orbits, and a real-data fit to the Hudson Bay lynx-hare series with parameter confidence intervals, AIC/BIC model comparison, and held-out validation.

Author: Kokouvi Ferdinand DJATA - GitHub: [@ferdioaivision](https://github.com/ferdioaivision) (Ferdio AI Vision). Tested with Python 3.12 / 3.14.

---

## 1. Mathematical model

```
dx/dt = alpha * x - beta * x * y        x: prey,      alpha: prey growth rate
dy/dt = delta * x * y - gamma * y       y: predator,  gamma: predator mortality
```

The non-trivial equilibrium is `(gamma/delta, alpha/beta)`. The quantity

```
H(x, y) = delta*x - gamma*ln(x) + beta*y - alpha*ln(y)
```

is constant along every exact solution, so orbits are closed level curves of `H`: a family of neutrally stable closed orbits (a centre), **not** limit cycles. Each initial condition has its own orbit.

Integration uses `scipy.integrate.solve_ivp` (RK45, `rtol = atol = 1e-8`). Since RK45 does not preserve `H` exactly, its drift along a numerical trajectory checks the solver: for the default parameters, `max |H - H0| = 1.9e-7` (relative `6.3e-7`) over 100 time units.

The default initial state (10, 5) is close to the equilibrium (4, 2.75). A start far from it (e.g. (40, 9)) makes the prey almost extinct for most of the run and the noisy data mostly noise floor, and the app warns about it.

An extended **Rosenzweig-MacArthur** model (`RosenzweigMacArthurParams`, `simulate_rosenzweig_macarthur`) is also provided, adding logistic prey growth (carrying capacity `K`) and Holling Type II saturating predation (handling time `h`), which produces either damped oscillations to a stable equilibrium or true limit cycles depending on the Hopf stability threshold.

![Simulation](figures/simulation_overview.png)

## 2. Machine learning: one-step, SINDy discovery & multi-step rollout

Task: `[prey(t), predator(t)] -> [prey(t+1), predator(t+1)]` on a simulated trajectory with Gaussian observation noise (standard deviation = 5 % of the mean population, values clipped below at 0.1; 0.1 % of observations are clipped). Chronological 80/20 split, no shuffling.

Four predictors are compared. **Persistence** (`next = current`) is the reference: with a time step of about 0.1, consecutive states are nearly identical, so it already scores R2 close to 1. **SINDy (derivative)** (`SINDyPredictor`) estimates smoothed derivatives via Savitzky-Golay filtering, discovers sparse degree-2 polynomial ODEs via Sequentially Thresholded Least Squares (STLSQ), and integrates forward with RK4.

From 5 % noisy data on a single orbit, SINDy recovers:
`dx/dt = 1.098*x - 0.399*x*y` (true: `1.1*x - 0.4*x*y`) and `dy/dt = -0.398*y + 0.099*x*y` (true: `-0.4*y + 0.1*x*y`).

**A. Same orbit** (test window on the same closed orbit as the training data):

| Model | R2 prey | R2 predator | Prey MSE / persistence | Predator MSE / persistence |
|---|---|---|---|---|
| Persistence | 0.989 | 0.983 | 1.00 | 1.00 |
| LinearRegression | 0.993 | 0.987 | 0.59 | 0.75 |
| RandomForestRegressor | 0.996 | 0.990 | 0.36 | 0.60 |
| SINDy (derivative) | 0.996 | 0.988 | 0.36 | 0.70 |

**B. Unseen orbits** (same system, other initial conditions, models not retrained). MSE relative to persistence, prey / predator (above 1 = worse than repeating the current state):

| Model | Inner orbit | Outer orbit |
|---|---|---|
| LinearRegression | 0.80 / 0.92 | 0.64 / 0.63 |
| RandomForestRegressor | 9.3 / 29 | 11.5 / 16 |
| SINDy (derivative) | 0.77 / 0.93 | 0.10 / 0.48 |

**C. Multi-step recursive rollout (150 steps)** from the first test state (R2 prey / predator):

| Model | R2 prey | R2 predator | Prey MSE / persistence |
|---|---|---|---|
| Persistence | -0.609 | -0.026 | 1.00 |
| LinearRegression | 0.230 | 0.265 | 0.48 |
| RandomForestRegressor | -0.378 | -0.407 | 0.86 |
| SINDy (derivative) | 0.996 | 0.991 | 0.0027 |

![Generalization](figures/generalization.png)

**Interpretation.** Within the training orbit the models look close, and the random forest appears strong. On unseen orbits the forest is 9 to 29 times worse than persistence because tree ensembles predict piecewise-constant values inside the training convex hull and cannot extrapolate. In contrast, learning the underlying derivative equations with **SINDy** recovers the governing physics, beats persistence on unseen orbits, and remains accurate over 150-step recursive rollouts (`R2 > 0.99`). Multi-orbit training (`train_on_multiple_orbits`) is also available in `src/ai_model.py` and the Streamlit app.

## 3. Fit to real data: Hudson Bay lynx-hare, 1900-1920

Data: `data/lynx_hare_real.csv`, pelts traded to the Hudson's Bay Company (thousands), a **proxy** for abundance, not population counts. The 21 yearly values are those tabulated in J. Mahaffy's lecture slides (Math 636, San Diego State University, see references). Several versions of this series exist (other compilations differ), so results are specific to this one.

Method (`src/real_data_validation.py`):
- The model is fitted in the units of the data. `alpha` and `gamma` (per year) keep their meaning; `beta` and `delta` absorb the pelts-to-population scale and are not biological rates. The initial state is fitted too.
- Loss: squared residuals, each species divided by its own standard deviation (absolute amplitudes are kept).
- The loss has many local minima (mostly with a wrong cycle period), so the optimisation is restarted from 60 random points: 37 of them reach the best solution.

Results:

| Quantity | Value |
|---|---|
| alpha / gamma | 0.482 / 0.918 per year |
| Fitted cycle period | 10.4 years |
| R2 hare / lynx | 0.956 / 0.965 |
| RMSE hare / lynx | 4.4 / 3.0 thousand pelts |
| Fitted equilibrium (hare, lynx) | (33.6, 19.4), observed means (34.1, 20.2) |

Cross-check with a published fit: minimising the plain sum of squared errors (`python src/real_data_validation.py --unweighted`) gives a sum of squared errors of 594.7 with alpha = 0.481, gamma = 0.926, beta = 0.0248, delta = 0.0275, which matches the fit reported in Mahaffy's slides (594.9; 0.481, 0.927, 0.0248, 0.0276). The weighted fit above differs slightly because it gives both species equal weight.

Hold-out check: refitted on 1900-1912 only, the forecast for 1913-1920 has an RMSE of 3.3 (hare) and 3.2 (lynx) thousand pelts, against 24.7 and 16.7 for a constant forecast at the training mean.

![Real data fit](figures/real_vs_fitted.png)

## 4. Project structure

```
lotka-volterra-ai-simulator/
├── .github/workflows/ci.yml      # GitHub Actions pytest + CLI checks
├── data/
│   ├── population_data.csv       # generated by src/simulation.py
│   └── lynx_hare_real.csv
├── figures/                      # produced by the notebook and real_data_validation.py
├── notebooks/main_analysis.ipynb
├── src/
│   ├── simulation.py             # Classical LV + Rosenzweig-MacArthur + multi-orbit
│   ├── ai_model.py               # Persistence, Linear, RF, SINDy, multi-orbit & rollout
│   └── real_data_validation.py   # Multi-start LV & RM fit, Jacobian CI, AIC/BIC, hold-out
├── tests/                        # pytest unit & integration suite
├── app.py                        # Streamlit app (3 tabs)
├── requirements.txt
└── requirements-dev.txt
```

## 5. Installation and usage

All commands are run from the repository root.

```bash
git clone https://github.com/ferdioaivision/lotka-volterra-ai-simulator.git
cd lotka-volterra-ai-simulator
pip install -r requirements-dev.txt

pytest -v                            # run the automated test suite
python src/simulation.py             # generates data/population_data.csv, prints the invariant drift
python src/ai_model.py               # same-orbit, unseen-orbit, SINDy & rollout evaluation
python src/real_data_validation.py   # multi-start fit + hold-out, saves figures/real_vs_fitted.png
python src/real_data_validation.py --unweighted   # plain least squares, for comparison with the published fit
streamlit run app.py                 # interactive app
```

The notebook must be run from the `notebooks/` folder.

## 6. Limitations and future work

- Simulated data: a noisy exact solution of the model itself, so the machine-learning results say nothing about real ecosystems.
- Real data: 21 points per species, one region, pelt counts as a proxy. Jacobian-based parameter confidence intervals and Monte Carlo trajectory bands assume locally linear Gaussian errors. The series is a compilation of trading records, several versions of it circulate, and the lineage of this particular version is not documented in the slides it is taken from.
- Environmental stochasticity / seasonality (time-varying growth rates) could be added in future extensions.

## 7. References

1. Lotka, A. J. (1925). *Elements of Physical Biology*.
2. Volterra, V. (1926). Fluctuations in the abundance of a species considered mathematically. *Nature*, 118.
3. Mahaffy, J. M. *Math 636 - Mathematical Modeling, Continuous Models: Lotka-Volterra* (lecture slides, San Diego State University, dated Fall 2018): source of the 1900-1920 table and of the published fit used as a cross-check. https://jmahaffy.sdsu.edu/courses/f17/math636/beamer/lotvol-04.pdf
4. Underlying Hudson's Bay Company records, compiled among others in: MacLulich, D. A. (1937), *Fluctuations in the numbers of the varying hare (Lepus americanus)*; Elton, C. & Nicholson, M. (1942), The ten-year cycle in numbers of the lynx in Canada, *Journal of Animal Ecology*, 11; Odum, E. P. (1953), *Fundamentals of Ecology*.
5. SciPy documentation: `scipy.integrate.solve_ivp`, `scipy.optimize.least_squares`.
