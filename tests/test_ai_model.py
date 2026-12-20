import numpy as np

from src.ai_model import (
    FOREST,
    LINEAR,
    PERSISTENCE,
    SINDY,
    SINDyPredictor,
    _chronological_split,
    create_supervised_dataset,
    results_to_frame,
    rollout_evaluation,
    train_and_evaluate,
    train_on_multiple_orbits,
    unseen_orbit_evaluation,
)
from src.simulation import LotkaVolterraParams, generate_noisy_dataset, simulate


def test_supervised_dataset_and_chronological_split():
    df = generate_noisy_dataset(simulate(LotkaVolterraParams(), t_span=(0, 20), t_eval_points=100), noise_level=0.0)
    X, y = create_supervised_dataset(df)
    assert X.shape == (99, 2)
    assert y.shape == (99, 2)
    assert np.allclose(X[1:], y[:-1])

    X_tr, X_te, y_tr, y_te = _chronological_split(X, y, test_size=0.2)
    assert len(X_tr) == 79
    assert len(X_te) == 20
    assert np.allclose(X_tr[-1], y_tr[-2])
    assert np.allclose(y_tr[-1], X_te[0])


def test_sindy_discovers_equations_and_generalizes_on_unseen_orbits():
    params = LotkaVolterraParams()
    noisy = generate_noisy_dataset(simulate(params, t_span=(0, 100), t_eval_points=1000), noise_level=0.05, random_seed=42)
    models, results, (X_test, y_test) = train_and_evaluate(noisy, verbose=False)

    frame = results_to_frame(results)
    assert set([PERSISTENCE, LINEAR, FOREST, SINDY]).issubset(frame.index)

    sindy: SINDyPredictor = models[SINDY]
    eqs = sindy.equations()
    assert "x*y" in eqs["dx/dt"] and "x" in eqs["dx/dt"]
    assert "x*y" in eqs["dy/dt"] and "y" in eqs["dy/dt"]

    unseen = unseen_orbit_evaluation(models, params, noise_level=0.05, verbose=False)
    for orbit_df in unseen.values():
        assert orbit_df.loc[SINDY, "mse_prey_vs_persistence"] < 1.0
        assert orbit_df.loc[SINDY, "mse_predator_vs_persistence"] < 1.0
        assert orbit_df.loc[FOREST, "mse_prey_vs_persistence"] > 1.0


def test_multi_orbit_training_and_rollout_evaluation():
    params = LotkaVolterraParams()
    noisy = generate_noisy_dataset(simulate(params, t_span=(0, 100), t_eval_points=1000), noise_level=0.05, random_seed=42)
    _, _, (X_test, y_test) = train_and_evaluate(noisy, verbose=False)

    multi_models = train_on_multiple_orbits(params, scales=(0.5, 1.0, 1.4), noise_level=0.05)
    roll_df, traj = rollout_evaluation(multi_models, X_test, y_test, horizon=80)

    assert len(roll_df) == 4
    assert traj[SINDY].shape == (80, 2)
    assert np.isfinite(traj[SINDY]).all()
    assert roll_df.loc[SINDY, "r2_prey"] > 0.7
