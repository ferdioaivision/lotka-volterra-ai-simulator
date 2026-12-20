"""
Streamlit Application - Lotka-Volterra AI Simulator
---------------------------------------------------
Three tabs: interactive simulation (Classical LV & Rosenzweig-MacArthur),
machine learning (one-step, SINDy derivative discovery, multi-orbit training,
and recursive rollout), and real-data validation with uncertainty & comparison.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ai_model import (FOREST, LINEAR, PERSISTENCE, SINDY, evaluate,
                          results_to_frame, rollout_evaluation,
                          train_and_evaluate, train_on_multiple_orbits,
                          unseen_orbit_evaluation, create_supervised_dataset)
from src.real_data_validation import (fit_lotka_volterra,
                                      fit_rosenzweig_macarthur, holdout_check,
                                      load_real_data,
                                      prediction_confidence_band, simulate_fit,
                                      simulate_rm_fit, validate_real_data_df)
from src.simulation import (LotkaVolterraParams, RosenzweigMacArthurParams,
                            generate_noisy_dataset, invariant_drift, simulate,
                            simulate_multiple_orbits,
                            simulate_rosenzweig_macarthur)

st.set_page_config(page_title="Lotka-Volterra AI Simulator", layout="wide", initial_sidebar_state="expanded")

st.title("Lotka-Volterra Population Dynamics Simulator")
st.caption("Mathematics & ML project | Classical LV & Rosenzweig-MacArthur, SINDy discovery, real-data uncertainty")

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Ecological Model")
model_choice = st.sidebar.radio(
    "Model family",
    ["Classical Lotka-Volterra", "Rosenzweig-MacArthur"],
    help="Classical LV yields neutrally stable closed orbits; Rosenzweig-MacArthur adds logistic prey growth (K) and Holling Type II saturation (h).",
)

st.sidebar.header("Model Parameters")
if model_choice == "Classical Lotka-Volterra":
    alpha = st.sidebar.slider("alpha - Prey growth rate", 0.1, 2.0, 1.1, 0.05)
    beta = st.sidebar.slider("beta - Predation rate", 0.05, 1.0, 0.4, 0.05)
    delta = st.sidebar.slider("delta - Predator efficiency", 0.01, 0.5, 0.1, 0.01)
    gamma = st.sidebar.slider("gamma - Predator mortality", 0.1, 2.0, 0.4, 0.05)
    model_tuple = (alpha, beta, delta, gamma)
else:
    r = st.sidebar.slider("r - Prey growth rate", 0.2, 2.5, 1.0, 0.05)
    K = st.sidebar.slider("K - Carrying capacity", 10.0, 100.0, 50.0, 2.0)
    a = st.sidebar.slider("a - Attack rate", 0.05, 0.8, 0.3, 0.02)
    h = st.sidebar.slider("h - Handling time", 0.02, 1.0, 0.4, 0.02)
    e = st.sidebar.slider("e - Conversion efficiency", 0.1, 1.0, 0.6, 0.05)
    m = st.sidebar.slider("m - Predator mortality", 0.05, 1.5, 0.3, 0.05)
    model_tuple = (r, K, a, h, e, m)

st.sidebar.header("Initial Conditions")
x0 = st.sidebar.slider("Initial prey population", 2.0, 100.0, 10.0, 1.0)
y0 = st.sidebar.slider("Initial predator population", 1.0, 50.0, 5.0, 1.0)

st.sidebar.header("Simulation Settings")
t_end = st.sidebar.slider("Simulation duration", 10, 200, 100, 5)
t_eval_points = st.sidebar.slider("Sampling points", 200, 2000, 1000, 100,
                                  help="Controls time step dt = duration / (points - 1), affecting numerical drift and ML persistence difficulty.")
noise = st.sidebar.slider("Observation noise level", 0.0, 0.20, 0.05, 0.01,
                          help="Noise standard deviation as a fraction of the mean population")


def _build_params(choice: str, vals: tuple, init_x: float, init_y: float):
    if choice == "Classical Lotka-Volterra":
        return LotkaVolterraParams(*vals, x0=init_x, y0=init_y)
    return RosenzweigMacArthurParams(*vals, x0=init_x, y0=init_y)


try:
    params = _build_params(model_choice, model_tuple, x0, y0)
    if isinstance(params, LotkaVolterraParams):
        clean_df = simulate(params, t_span=(0, t_end), t_eval_points=t_eval_points)
    else:
        clean_df = simulate_rosenzweig_macarthur(params, t_span=(0, t_end), t_eval_points=t_eval_points)
    noisy_df = generate_noisy_dataset(clean_df, noise_level=noise)
except Exception as exc:
    st.error(f"Simulation failed: {exc}")
    st.stop()

tab_sim, tab_ml, tab_real = st.tabs(["1. Simulation", "2. Machine learning", "3. Real data & validation"])

# ------------------------------------------------------------------ tab 1
with tab_sim:
    x_eq, y_eq = params.equilibrium
    if isinstance(params, LotkaVolterraParams):
        drift = invariant_drift(params, clean_df)
        m1, m2, m3 = st.columns(3)
        m1.metric("Equilibrium (prey, predator)", f"({x_eq:.2f}, {y_eq:.2f})")
        m2.metric("Invariant drift (max relative)", f"{drift['max_rel']:.1e}",
                  help="H = delta*x - gamma*ln(x) + beta*y - alpha*ln(y) is constant along exact solutions.")
        m3.metric("Lowest prey value", f"{clean_df['prey'].min():.3g}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Equilibrium (prey, predator)", f"({x_eq:.2f}, {y_eq:.2f})")
        m2.metric("Dynamical regime", params.regime)
        m3.metric("Lowest prey value", f"{clean_df['prey'].min():.3g}")

    if clean_df["prey"].min() < 0.1 or clean_df["predator"].min() < 0.1:
        st.warning("A population falls below 0.1: this orbit spends long periods near extinction and the noisy data are dominated by clipping.")

    show_multi = st.checkbox("Overlay multiple orbits in phase portrait (0.4x, 1.0x, 1.8x equilibrium offset)", value=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Temporal evolution")
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(x=clean_df["time"], y=clean_df["prey"], mode="lines", name="Prey (clean)", line=dict(color="#1f77b4", width=2)))
        fig_time.add_trace(go.Scatter(x=clean_df["time"], y=clean_df["predator"], mode="lines", name="Predator (clean)", line=dict(color="#d62728", width=2)))
        if noise > 0:
            fig_time.add_trace(go.Scatter(x=noisy_df["time"], y=noisy_df["prey_noisy"], mode="markers", name="Prey (noisy)", marker=dict(color="#1f77b4", size=3, opacity=0.4)))
            fig_time.add_trace(go.Scatter(x=noisy_df["time"], y=noisy_df["predator_noisy"], mode="markers", name="Predator (noisy)", marker=dict(color="#d62728", size=3, opacity=0.4)))
        fig_time.update_layout(xaxis_title="Time", yaxis_title="Population", template="plotly_white", height=450,
                               legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                               margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_time)

    with col2:
        st.subheader("Phase portrait (prey vs predator)")
        fig_phase = go.Figure()
        if show_multi:
            palette = ["#9467bd", "#2ca02c", "#17becf"]
            multi_orbits = simulate_multiple_orbits(params, scales=(0.4, 1.0, 1.8), t_span=(0, t_end), t_eval_points=t_eval_points)
            for (lbl, o_df), col in zip(multi_orbits.items(), palette):
                fig_phase.add_trace(go.Scatter(x=o_df["prey"], y=o_df["predator"], mode="lines", name=lbl, line=dict(color=col, width=2)))
        else:
            fig_phase.add_trace(go.Scatter(x=clean_df["prey"], y=clean_df["predator"], mode="lines", name="Trajectory", line=dict(color="#2ca02c", width=2)))
        fig_phase.add_trace(go.Scatter(x=[clean_df["prey"].iloc[0]], y=[clean_df["predator"].iloc[0]], mode="markers", name="Initial state",
                                       marker=dict(color="black", size=10, symbol="circle-open", line=dict(width=2))))
        fig_phase.add_trace(go.Scatter(x=[x_eq], y=[y_eq], mode="markers", name="Equilibrium", marker=dict(color="#ff7f0e", size=10, symbol="x")))
        fig_phase.update_layout(xaxis_title="Prey population", yaxis_title="Predator population", template="plotly_white",
                                height=450, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_phase)

    st.subheader("Generated dataset (for the ML tab)")
    st.dataframe(noisy_df.head(10))
    st.download_button("Download dataset as CSV", data=noisy_df.to_csv(index=False).encode("utf-8"),
                       file_name="lotka_volterra_dataset.csv", mime="text/csv")
    st.caption("Method: scipy.integrate.solve_ivp, RK45, rtol=atol=1e-8. Noise: Gaussian, standard deviation = noise level x mean population, "
               "values clipped below at 0.1.")


# ------------------------------------------------------------------ tab 2
@st.cache_data(show_spinner=False)
def run_ml(choice: str, vals: tuple, init_x: float, init_y: float, duration: int, n_pts: int, noise_lvl: float, multi_orbit: bool, horizon: int):
    p = _build_params(choice, vals, init_x, init_y)
    base_df = simulate(p, (0, duration), n_pts) if isinstance(p, LotkaVolterraParams) else simulate_rosenzweig_macarthur(p, (0, duration), n_pts)
    data = generate_noisy_dataset(base_df, noise_level=noise_lvl)

    _, base_results, (X_test, y_test) = train_and_evaluate(data, verbose=False)
    if multi_orbit:
        models = train_on_multiple_orbits(p, noise_level=noise_lvl, t_span=(0, duration), t_eval_points=n_pts)
        results = [evaluate(name, y_test, m.predict(X_test)) for name, m in models.items()]
    else:
        models, results, (X_test, y_test) = train_and_evaluate(data, verbose=False)

    unseen = unseen_orbit_evaluation(models, p, noise_level=noise_lvl, t_span=(0, duration), t_eval_points=n_pts, verbose=False)
    preds = {name: m.predict(X_test) for name, m in models.items()}
    sindy_eq = models[SINDY].equations() if SINDY in models else {}
    rollout_df, rollout_traj = rollout_evaluation(models, X_test, y_test, horizon=horizon)
    return results_to_frame(results), unseen, y_test, preds, sindy_eq, rollout_df, rollout_traj


with tab_ml:
    st.subheader("One-step prediction, SINDy equation discovery & multi-step rollout")
    st.markdown("Compares **Persistence**, **LinearRegression**, **RandomForestRegressor**, and **SINDy** (sparse derivative identification integrated with RK4).")

    c_opt1, c_opt2 = st.columns(2)
    train_mode = c_opt1.radio("Training regime", ["Single orbit (80% chronological)", "Multiple orbits (0.5x, 0.8x, 1.0x, 1.4x)"], horizontal=True)
    rollout_horizon = c_opt2.slider("Multi-step recursive rollout horizon", 20, 300, 120, 10)
    multi_orbit_flag = train_mode.startswith("Multiple")

    ml_table, unseen, y_test, preds, sindy_eq, rollout_df, rollout_traj = run_ml(
        model_choice, model_tuple, x0, y0, t_end, t_eval_points, noise, multi_orbit_flag, rollout_horizon
    )

    if sindy_eq:
        st.info(f"**Discovered SINDy ODEs:**  `dx/dt = {sindy_eq['dx/dt']}`  |  `dy/dt = {sindy_eq['dy/dt']}`")

    st.markdown("**A. Test trajectory (one-step-ahead)**")
    st.dataframe(ml_table.round(4))

    fig_ml = go.Figure()
    fig_ml.add_trace(go.Scatter(y=y_test[:, 0], mode="lines", name="Prey (observed)", line=dict(color="black", width=1.5)))
    for name, style in [
        (LINEAR, dict(color="#1f77b4", dash="dash")),
        (FOREST, dict(color="#d62728", dash="dot")),
        (SINDY, dict(color="#2ca02c", width=2)),
    ]:
        fig_ml.add_trace(go.Scatter(y=preds[name][:, 0], mode="lines", name=f"{name} (prey)", line=style))
    fig_ml.update_layout(template="plotly_white", height=360, xaxis_title="Test sample index", yaxis_title="Prey population",
                         margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_ml)

    st.markdown("**B. Unseen orbits** - same system, other initial conditions, models NOT retrained.")
    for label, table in unseen.items():
        st.markdown(f"*{label}*")
        st.dataframe(table.round(4))

    st.markdown(f"**C. Recursive multi-step rollout ({min(rollout_horizon, len(y_test))} steps)** - phase-space trajectory from a single initial test state")
    st.dataframe(rollout_df.round(4))
    steps_shown = min(rollout_horizon, len(y_test))
    fig_roll = go.Figure()
    fig_roll.add_trace(go.Scatter(x=y_test[:steps_shown, 0], y=y_test[:steps_shown, 1], mode="lines", name="Observed", line=dict(color="black", width=2)))
    for name, style in [
        (LINEAR, dict(color="#1f77b4", dash="dash")),
        (FOREST, dict(color="#d62728", dash="dot")),
        (SINDY, dict(color="#2ca02c", width=2)),
    ]:
        tr = rollout_traj[name]
        fig_roll.add_trace(go.Scatter(x=tr[:, 0], y=tr[:, 1], mode="lines", name=name, line=style))
    fig_roll.update_layout(template="plotly_white", height=380, xaxis_title="Prey population", yaxis_title="Predator population",
                           margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_roll)
    st.caption("A ratio above 1 in the *_vs_persistence columns means the model is worse than simply repeating the current state.")


# ------------------------------------------------------------------ tab 3
@st.cache_data(show_spinner=False)
def run_real_fit(csv_payload: str, n_train_split: int, compare_rm: bool):
    from io import StringIO
    df = pd.read_csv(StringIO(csv_payload))
    fit_lv = fit_lotka_volterra(df, n_starts=25)
    ho = holdout_check(df, n_train=n_train_split, n_starts=15)
    t = (df["year"].to_numpy(dtype=float) - df["year"].iloc[0])
    t_fine = np.linspace(t[0], t[-1], 300)
    band_lv = prediction_confidence_band(fit_lv, t_fine, n_samples=60)
    fit_rm = fit_rosenzweig_macarthur(df, n_starts=20) if compare_rm else None
    return df, fit_lv, ho, t_fine, band_lv, fit_rm


with tab_real:
    st.subheader("Real-data validation, uncertainty & model comparison")
    st.markdown("Fits ODE models directly in data units using multi-start least squares, estimates 95% parameter confidence intervals from the Jacobian, and evaluates out-of-sample forecasting.")

    uploaded = st.file_uploader("Optional: upload custom CSV (columns: year/time, hare/prey, lynx/predator)", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            source_df = validate_real_data_df(raw_df)
            st.success(f"Loaded custom dataset ({len(source_df)} observations).")
        except Exception as exc:
            st.error(f"Invalid CSV file: {exc}")
            st.stop()
    else:
        source_df = load_real_data()

    max_train = max(len(source_df) - 2, 5)
    default_train = min(13, max_train)
    c_ctrl1, c_ctrl2 = st.columns(2)
    n_train_split = c_ctrl1.slider(
        "Hold-out training observations",
        min_value=5,
        max_value=max_train,
        value=default_train,
        help="Fit on the first N points and forecast the remaining observations.",
    )
    compare_rm = c_ctrl2.checkbox("Compare with Rosenzweig-MacArthur (AIC / BIC)", value=True)

    with st.spinner("Running multi-start optimisation and uncertainty estimation..."):
        real_df, fit_lv, ho, t_fine, band_lv, fit_rm = run_real_fit(
            source_df.to_csv(index=False), n_train_split, compare_rm
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("alpha (per year)", f"{fit_lv.params['alpha']:.3f}")
    c2.metric("gamma (per year)", f"{fit_lv.params['gamma']:.3f}")
    c3.metric("Fitted cycle period", f"{fit_lv.period:.1f} years")
    c4.metric("R2 hare / lynx", f"{fit_lv.metrics['hare']['r2']:.2f} / {fit_lv.metrics['lynx']['r2']:.2f}")

    if fit_lv.param_ci:
        ci_rows = [
            {
                "Parameter": k,
                "Estimate": fit_lv.params[k],
                "95% CI Low": fit_lv.param_ci[k][0],
                "95% CI High": fit_lv.param_ci[k][1],
            }
            for k in ["alpha", "beta", "delta", "gamma", "x0", "y0"]
        ]
        with st.expander("Parameter estimates and 95% confidence intervals (Lotka-Volterra)"):
            st.dataframe(pd.DataFrame(ci_rows).set_index("Parameter").round(5))

    years = real_df["year"].to_numpy(dtype=float)
    fine_lv = simulate_fit(fit_lv.theta, t_fine)
    x_fine = years[0] + t_fine

    fig_real = go.Figure()
    fig_real.add_trace(go.Scatter(
        x=np.concatenate([x_fine, x_fine[::-1]]),
        y=np.concatenate([band_lv["hare_high"], band_lv["hare_low"][::-1]]),
        fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(color="rgba(255,255,255,0)"),
        name="Hare 90% CI band", hoverinfo="skip",
    ))
    fig_real.add_trace(go.Scatter(
        x=np.concatenate([x_fine, x_fine[::-1]]),
        y=np.concatenate([band_lv["lynx_high"], band_lv["lynx_low"][::-1]]),
        fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(color="rgba(255,255,255,0)"),
        name="Lynx 90% CI band", hoverinfo="skip",
    ))
    fig_real.add_trace(go.Scatter(x=years, y=real_df["hare"], mode="markers", name="Hare (observed)", marker=dict(color="#1f77b4")))
    fig_real.add_trace(go.Scatter(x=years, y=real_df["lynx"], mode="markers", name="Lynx (observed)", marker=dict(color="#d62728", symbol="square")))
    fig_real.add_trace(go.Scatter(x=x_fine, y=fine_lv[0], mode="lines", name="Hare (LV fitted)", line=dict(color="#1f77b4")))
    fig_real.add_trace(go.Scatter(x=x_fine, y=fine_lv[1], mode="lines", name="Lynx (LV fitted)", line=dict(color="#d62728")))

    if fit_rm is not None:
        fine_rm = simulate_rm_fit(fit_rm.theta, t_fine)
        fig_real.add_trace(go.Scatter(x=x_fine, y=fine_rm[0], mode="lines", name="Hare (RM fitted)", line=dict(color="#1f77b4", dash="dot")))
        fig_real.add_trace(go.Scatter(x=x_fine, y=fine_rm[1], mode="lines", name="Lynx (RM fitted)", line=dict(color="#d62728", dash="dot")))

    fig_real.update_layout(template="plotly_white", height=430, xaxis_title="Year / Time", yaxis_title="Abundance / Pelts",
                           margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_real)

    col_res, col_cmp = st.columns(2)
    with col_res:
        st.markdown("**Residuals diagnostic (observed - fitted LV)**")
        fig_res = go.Figure()
        fig_res.add_trace(go.Bar(x=years, y=fit_lv.residuals["hare"], name="Hare residual", marker_color="#1f77b4", opacity=0.7))
        fig_res.add_trace(go.Bar(x=years, y=fit_lv.residuals["lynx"], name="Lynx residual", marker_color="#d62728", opacity=0.7))
        fig_res.update_layout(template="plotly_white", height=300, barmode="group", xaxis_title="Year / Time", yaxis_title="Residual",
                              margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_res)

    with col_cmp:
        if fit_rm is not None:
            st.markdown("**Model comparison (Lotka-Volterra vs Rosenzweig-MacArthur)**")
            cmp_df = pd.DataFrame([
                {
                    "Model": fit_lv.model_name,
                    "Params": 6,
                    "SSE": fit_lv.sse,
                    "R2 Hare": fit_lv.metrics["hare"]["r2"],
                    "R2 Lynx": fit_lv.metrics["lynx"]["r2"],
                    "AIC": fit_lv.aic,
                    "BIC": fit_lv.bic,
                },
                {
                    "Model": fit_rm.model_name,
                    "Params": 8,
                    "SSE": fit_rm.sse,
                    "R2 Hare": fit_rm.metrics["hare"]["r2"],
                    "R2 Lynx": fit_rm.metrics["lynx"]["r2"],
                    "AIC": fit_rm.aic,
                    "BIC": fit_rm.bic,
                },
            ]).set_index("Model")
            st.dataframe(cmp_df.round(3))
            best_aic = cmp_df["AIC"].idxmin()
            best_bic = cmp_df["BIC"].idxmin()
            st.caption(f"Lower AIC/BIC is better (penalises extra parameters): AIC favours **{best_aic}**, BIC favours **{best_bic}**.")

    st.markdown(f"**Hold-out check:** refitting on {years[0]:g}-{years[ho['n_train'] - 1]:g} only, the forecast for the remaining {len(years) - ho['n_train']} points has an RMSE of "
                f"{ho['hare']['rmse']:.1f} (hare) and {ho['lynx']['rmse']:.1f} (lynx), versus "
                f"{ho['hare']['rmse_mean_baseline']:.1f} and {ho['lynx']['rmse_mean_baseline']:.1f} for a constant forecast at the training mean.")
