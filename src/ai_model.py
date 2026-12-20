"""
AI Model Module - One-step-ahead prediction
-------------------------------------------
Task: X(t) = [prey(t), predator(t)]  ->  y(t) = [prey(t+1), predator(t+1)].

Three predictors are compared:
  * Persistence   : predicts y(t+1) = X(t). With a small time step consecutive
                    states are almost identical, so this "do nothing" baseline
                    already scores a very high R2. Any model must be judged
                    against it, not against zero.
  * LinearRegression
  * RandomForestRegressor

Two evaluations are provided:
  1. Same-orbit test: chronological 80/20 split of ONE trajectory. The test
     window lies on the same closed orbit as the training data.
  2. Unseen-orbit test: the models trained on one orbit are applied to other
     orbits (different initial conditions, same model parameters). This is the
     evaluation that measures whether a model learned the dynamics or only
     memorised one orbit.

Dataset format: columns ['time', 'prey_noisy', 'predator_noisy'].
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

try:  # imported as part of the "src" package (Streamlit app)
    from .simulation import (DATA_DIR, MIN_POPULATION, LotkaVolterraParams,
                             RosenzweigMacArthurParams, generate_noisy_dataset,
                             simulate, simulate_rosenzweig_macarthur)
except ImportError:  # run as a script / from the notebook with src on sys.path
    from simulation import (DATA_DIR, MIN_POPULATION, LotkaVolterraParams,
                            RosenzweigMacArthurParams, generate_noisy_dataset,
                            simulate, simulate_rosenzweig_macarthur)

PERSISTENCE = "Persistence (baseline)"
LINEAR = "LinearRegression"
FOREST = "RandomForestRegressor"
SINDY = "SINDy (derivative)"


@dataclass
class ModelEvaluation:
    model_name: str
    mse_prey: float
    mse_predator: float
    r2_prey: float
    r2_predator: float


class PersistenceBaseline:
    """Predicts that the next state equals the current state."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.array(X, copy=True)


class SINDyPredictor:
    """
    Sparse Identification of Nonlinear Dynamics (SINDy) via Sequentially
    Thresholded Least Squares (STLSQ) on degree-2 polynomial features.

    Instead of mapping X(t) -> X(t+1) directly, it estimates derivatives
    [dx/dt, dy/dt] on smoothed trajectory segments and fits sparse ODEs over
    [1, x, y, x^2, x*y, y^2]. Predictions use a vectorized RK4 step of size dt.
    """

    FEATURE_NAMES = ("1", "x", "y", "x^2", "x*y", "y^2")

    def __init__(self, dt: float = 0.1, threshold: float = 0.03, savgol_window: int = 15, polyorder: int = 3):
        self.dt = float(dt)
        self.threshold = float(threshold)
        self.savgol_window = int(savgol_window)
        self.polyorder = int(polyorder)
        self.coef_: Optional[np.ndarray] = None  # shape (6, 2)

    @staticmethod
    def _library(Z: np.ndarray) -> np.ndarray:
        x, y = Z[:, 0], Z[:, 1]
        return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])

    def _extract_smoothed_segments(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstructs continuous trajectories so Savitzky-Golay never crosses orbit breaks."""
        breaks = np.where(np.max(np.abs(X[1:] - y[:-1]), axis=1) > 1e-9)[0] + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(X)]))

        states_list, derivs_list = [], []
        for s, e in zip(starts, ends):
            seg = np.vstack([X[s:e], y[e - 1:e]])
            seg_len = len(seg)
            win = min(self.savgol_window, seg_len if seg_len % 2 == 1 else seg_len - 1)
            if win >= max(self.polyorder + 2, 5):
                xs = savgol_filter(seg[:, 0], win, self.polyorder)
                ys = savgol_filter(seg[:, 1], win, self.polyorder)
                dx = savgol_filter(seg[:, 0], win, self.polyorder, deriv=1, delta=self.dt)
                dy = savgol_filter(seg[:, 1], win, self.polyorder, deriv=1, delta=self.dt)
                # Trim edge points where polynomial smoothing has higher boundary variance
                trim = min(2, (seg_len - 3) // 2)
                sl = slice(trim, seg_len - trim) if trim > 0 else slice(None)
                states_list.append(np.column_stack([xs[sl], ys[sl]]))
                derivs_list.append(np.column_stack([dx[sl], dy[sl]]))
            else:
                states_list.append(0.5 * (X[s:e] + y[s:e]))
                derivs_list.append((y[s:e] - X[s:e]) / self.dt)

        return np.vstack(states_list), np.vstack(derivs_list)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Z, dZ = self._extract_smoothed_segments(X, y)
        Theta = self._library(Z)

        coef = np.linalg.lstsq(Theta, dZ, rcond=None)[0]
        for _ in range(10):
            small = np.abs(coef) < self.threshold
            coef[small] = 0.0
            for col in range(dZ.shape[1]):
                active = ~small[:, col]
                if active.any():
                    coef[active, col] = np.linalg.lstsq(Theta[:, active], dZ[:, col], rcond=None)[0]
        self.coef_ = coef
        return self

    def _rhs(self, Z: np.ndarray) -> np.ndarray:
        return self._library(Z) @ self.coef_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("SINDyPredictor must be fitted before calling predict.")
        Z = np.asarray(X, dtype=float)
        dt = self.dt
        k1 = self._rhs(Z)
        k2 = self._rhs(Z + 0.5 * dt * k1)
        k3 = self._rhs(Z + 0.5 * dt * k2)
        k4 = self._rhs(Z + dt * k3)
        Z_next = Z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return np.clip(Z_next, MIN_POPULATION, 1e4)

    def equations(self, precision: int = 3) -> Dict[str, str]:
        """Human-readable representation of the discovered ODE system."""
        if self.coef_ is None:
            raise RuntimeError("SINDyPredictor must be fitted before formatting equations.")
        out = {}
        for col, lhs in enumerate(("dx/dt", "dy/dt")):
            terms = []
            for coeff, name in zip(self.coef_[:, col], self.FEATURE_NAMES):
                if abs(coeff) < 1e-6:
                    continue
                sign = "+" if coeff >= 0 else "-"
                mag = f"{abs(coeff):.{precision}f}"
                terms.append(f"{sign} {mag}" if name == "1" else f"{sign} {mag}*{name}")
            expr = " ".join(terms) if terms else "0"
            if expr.startswith("+ "):
                expr = expr[2:]
            out[lhs] = expr
        return out


def create_supervised_dataset(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts a time series into supervised format for one-step prediction.

    Returns:
        X: shape (n-1, 2) - state at t
        y: shape (n-1, 2) - state at t+1
    """
    data = df[["prey_noisy", "predator_noisy"]].to_numpy()
    return data[:-1], data[1:]


def _infer_dt(df: pd.DataFrame, default: float = 0.1) -> float:
    if "time" in df.columns and len(df) >= 2:
        return float(np.median(np.diff(df["time"].to_numpy(dtype=float))))
    return default


def build_models(random_state: int = 42, dt: float = 0.1, include_sindy: bool = True) -> Dict[str, object]:
    models: Dict[str, object] = {
        PERSISTENCE: PersistenceBaseline(),
        LINEAR: LinearRegression(),
        FOREST: RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state),
    }
    if include_sindy:
        models[SINDY] = SINDyPredictor(dt=dt)
    return models


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> ModelEvaluation:
    return ModelEvaluation(
        model_name=name,
        mse_prey=mean_squared_error(y_true[:, 0], y_pred[:, 0]),
        mse_predator=mean_squared_error(y_true[:, 1], y_pred[:, 1]),
        r2_prey=r2_score(y_true[:, 0], y_pred[:, 0]),
        r2_predator=r2_score(y_true[:, 1], y_pred[:, 1]),
    )


def results_to_frame(results: List[ModelEvaluation]) -> pd.DataFrame:
    """Results table, with the MSE ratio relative to the persistence baseline (<1 = better than baseline)."""
    df = pd.DataFrame([r.__dict__ for r in results]).set_index("model_name")
    base = df.loc[PERSISTENCE]
    df["mse_prey_vs_persistence"] = df["mse_prey"] / base["mse_prey"]
    df["mse_predator_vs_persistence"] = df["mse_predator"] / base["mse_predator"]
    return df


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42, verbose: bool = True,
                       include_sindy: bool = True):
    """
    Trains the models on the first (1 - test_size) of the trajectory and evaluates
    them on the remaining part (chronological split, no shuffling).

    Returns:
        trained_models, results (list of ModelEvaluation), (X_test, y_test)
    """
    X, y = create_supervised_dataset(df)
    X_train, X_test, y_train, y_test = _chronological_split(X, y, test_size)
    dt = _infer_dt(df)

    trained, results = {}, []
    for name, model in build_models(random_state, dt=dt, include_sindy=include_sindy).items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, y_test, model.predict(X_test)))
        trained[name] = model

    if verbose:
        print("\nSame-orbit test (chronological 80/20 split)")
        print(results_to_frame(results).round(4).to_string())
        if SINDY in trained:
            print("Discovered SINDy equations:", trained[SINDY].equations())
    return trained, results, (X_test, y_test)


def _chronological_split(X, y, test_size):
    n_train = int(len(X) * (1 - test_size))
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]


ModelParams = Union[LotkaVolterraParams, RosenzweigMacArthurParams]


def _scale_params(params: ModelParams, k: float) -> ModelParams:
    x_eq, y_eq = params.equilibrium
    cls = type(params)
    base = {f: getattr(params, f) for f in params.__dataclass_fields__ if f not in ("x0", "y0")}
    return cls(
        **base,
        x0=max(x_eq + k * (params.x0 - x_eq), 0.5),
        y0=max(y_eq + k * (params.y0 - y_eq), 0.5),
    )


def _simulate_params(params: ModelParams, t_span: Tuple[float, float], t_eval_points: int) -> pd.DataFrame:
    if isinstance(params, RosenzweigMacArthurParams):
        return simulate_rosenzweig_macarthur(params, t_span=t_span, t_eval_points=t_eval_points)
    return simulate(params, t_span=t_span, t_eval_points=t_eval_points)


def create_multi_orbit_dataset(
    params: ModelParams,
    scales: Tuple[float, ...] = (0.5, 0.8, 1.0, 1.4),
    noise_level: float = 0.05,
    t_span: Tuple[float, float] = (0, 100),
    t_eval_points: int = 1000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Builds stacked (X, y) pairs across multiple orbits without crossing orbit boundaries."""
    xs, ys = [], []
    dt = (t_span[1] - t_span[0]) / max(t_eval_points - 1, 1)
    for idx, scale in enumerate(scales):
        orbit_p = _scale_params(params, scale)
        noisy = generate_noisy_dataset(_simulate_params(orbit_p, t_span, t_eval_points), noise_level, seed + idx)
        X_i, y_i = create_supervised_dataset(noisy)
        xs.append(X_i)
        ys.append(y_i)
        dt = _infer_dt(noisy, dt)
    return np.vstack(xs), np.vstack(ys), dt


def train_on_multiple_orbits(
    params: ModelParams,
    scales: Tuple[float, ...] = (0.5, 0.8, 1.0, 1.4),
    noise_level: float = 0.05,
    t_span: Tuple[float, float] = (0, 100),
    t_eval_points: int = 1000,
    random_state: int = 42,
    include_sindy: bool = True,
) -> Dict[str, object]:
    """Trains models on multiple orbits of the same system to improve phase-space coverage."""
    X_all, y_all, dt = create_multi_orbit_dataset(
        params, scales=scales, noise_level=noise_level, t_span=t_span,
        t_eval_points=t_eval_points, seed=random_state,
    )
    trained = {}
    for name, model in build_models(random_state, dt=dt, include_sindy=include_sindy).items():
        model.fit(X_all, y_all)
        trained[name] = model
    return trained


def rollout_predict(
    model: object,
    x0: np.ndarray,
    n_steps: int,
    clip_min: float = MIN_POPULATION,
    clip_max: float = 1e4,
) -> np.ndarray:
    """Recursively feeds one-step predictions back into the model for n_steps."""
    state = np.asarray(x0, dtype=float).reshape(1, 2)
    traj = np.empty((n_steps, 2), dtype=float)
    for step in range(n_steps):
        nxt = np.clip(model.predict(state), clip_min, clip_max)
        traj[step] = nxt[0]
        state = nxt
    return traj


def rollout_evaluation(
    trained_models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    horizon: int = 150,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluates multi-step recursive forecasting from X_test[0] over `horizon` steps."""
    steps = min(int(horizon), len(y_test))
    if steps < 2:
        raise ValueError("Need at least 2 test steps for rollout evaluation.")
    y_sub = y_test[:steps]
    x0 = X_test[0]

    results, trajectories = [], {}
    for name, model in trained_models.items():
        pred = rollout_predict(model, x0, steps)
        trajectories[name] = pred
        results.append(evaluate(name, y_sub, pred))

    frame = results_to_frame(results)
    if verbose:
        print(f"\nMulti-step recursive rollout ({steps} steps)")
        print(frame.round(4).to_string())
    return frame, trajectories


def related_orbits(params: ModelParams, inner: float = 0.4, outer: float = 1.8) -> Dict[str, ModelParams]:
    """
    Two other orbits of the SAME system, obtained by scaling the initial
    distance to the equilibrium: a smaller orbit (inside the training orbit)
    and a larger one (outside it).
    """
    return {"inner orbit": _scale_params(params, inner), "outer orbit": _scale_params(params, outer)}


def unseen_orbit_evaluation(trained_models: Dict[str, object], params: ModelParams,
                            noise_level: float = 0.05, t_span=(0, 100), t_eval_points: int = 1000,
                            seed: int = 7, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Applies already-trained models to orbits they never saw during training."""
    out = {}
    for label, orbit_params in related_orbits(params).items():
        noisy = generate_noisy_dataset(_simulate_params(orbit_params, t_span, t_eval_points), noise_level, seed)
        X, y = create_supervised_dataset(noisy)
        results = [evaluate(name, y, model.predict(X)) for name, model in trained_models.items()]
        out[label] = results_to_frame(results)
        if verbose:
            print(f"\nUnseen {label} (x0={orbit_params.x0:.2f}, y0={orbit_params.y0:.2f})")
            print(out[label].round(4).to_string())
    return out


if __name__ == "__main__":
    csv_path = DATA_DIR / "population_data.csv"
    try:
        data = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise SystemExit(f"{csv_path} not found. Run 'python src/simulation.py' first to generate it.")

    models, _, (X_test, y_test) = train_and_evaluate(data)
    unseen_orbit_evaluation(models, LotkaVolterraParams())
    rollout_evaluation(models, X_test, y_test, horizon=150, verbose=True)
