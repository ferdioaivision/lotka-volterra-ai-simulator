import numpy as np
import pytest

from src.simulation import (
    MIN_POPULATION,
    LotkaVolterraParams,
    RosenzweigMacArthurParams,
    clipped_fraction,
    generate_noisy_dataset,
    invariant_drift,
    simulate,
    simulate_multiple_orbits,
    simulate_rosenzweig_macarthur,
)


def test_lv_params_validation_and_equilibrium():
    with pytest.raises(ValueError):
        LotkaVolterraParams(alpha=0.0)
    with pytest.raises(ValueError):
        LotkaVolterraParams(x0=-1.0)

    p = LotkaVolterraParams()
    assert p.equilibrium == pytest.approx((4.0, 2.75))


def test_lv_simulation_and_invariant_drift():
    p = LotkaVolterraParams()
    df = simulate(p, t_span=(0, 100), t_eval_points=500)
    assert list(df.columns) == ["time", "prey", "predator"]
    assert len(df) == 500
    assert (df[["prey", "predator"]].to_numpy() > 0).all()

    drift = invariant_drift(p, df)
    assert drift["max_rel"] < 1e-5


def test_noisy_dataset_reproducibility_and_clipping():
    df = simulate(LotkaVolterraParams(x0=40.0, y0=9.0), t_span=(0, 50), t_eval_points=300)
    n1 = generate_noisy_dataset(df, noise_level=0.05, random_seed=42)
    n2 = generate_noisy_dataset(df, noise_level=0.05, random_seed=42)
    assert np.allclose(n1["prey_noisy"], n2["prey_noisy"])
    assert (n1[["prey_noisy", "predator_noisy"]].to_numpy() >= MIN_POPULATION).all()
    frac = clipped_fraction(n1)
    assert 0.0 <= frac <= 1.0


def test_rosenzweig_macarthur_regimes_and_simulation():
    p_cycle = RosenzweigMacArthurParams()
    assert p_cycle.regime == "Limit cycle"
    x_eq, y_eq = p_cycle.equilibrium
    assert x_eq > 0 and y_eq > 0

    p_stable = RosenzweigMacArthurParams(K=15.0, h=0.05)
    assert p_stable.regime == "Stable equilibrium (damped spiral)"

    p_extinct = RosenzweigMacArthurParams(e=0.1, m=0.9, h=0.5)
    assert p_extinct.equilibrium == (p_extinct.K, 0.0)
    assert p_extinct.regime == "Predator extinction (K, 0)"

    df_rm = simulate_rosenzweig_macarthur(p_cycle, t_span=(0, 60), t_eval_points=300)
    assert list(df_rm.columns) == ["time", "prey", "predator"]
    assert len(df_rm) == 300
    assert (df_rm[["prey", "predator"]].to_numpy() > 0).all()


def test_simulate_multiple_orbits_both_models():
    lv_orbits = simulate_multiple_orbits(LotkaVolterraParams(), scales=(0.4, 1.0, 1.8), t_eval_points=100)
    rm_orbits = simulate_multiple_orbits(RosenzweigMacArthurParams(), scales=(0.4, 1.0, 1.8), t_eval_points=100)
    assert len(lv_orbits) == 3
    assert len(rm_orbits) == 3
    assert all(len(v) == 100 for v in lv_orbits.values())
    assert all(len(v) == 100 for v in rm_orbits.values())
