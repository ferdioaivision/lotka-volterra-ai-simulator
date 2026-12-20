import numpy as np
import pandas as pd
import pytest

from src.real_data_validation import (
    fit_lotka_volterra,
    fit_rosenzweig_macarthur,
    holdout_check,
    load_real_data,
    prediction_confidence_band,
    validate_real_data_df,
)


def test_load_real_data_and_missing_error(tmp_path):
    df = load_real_data()
    assert len(df) == 21
    assert list(df.columns) == ["year", "hare", "lynx"]

    with pytest.raises(FileNotFoundError):
        load_real_data(tmp_path / "does_not_exist.csv")


def test_validate_real_data_df():
    raw = pd.DataFrame({
        "Time": [2, 1, 3, 4, 5],
        "Prey": [10, 20, 15, 12, 18],
        "Predator": [5, 8, 6, 4, 7],
    })
    clean = validate_real_data_df(raw)
    assert list(clean.columns) == ["year", "hare", "lynx"]
    assert clean["year"].is_monotonic_increasing

    with pytest.raises(ValueError):
        validate_real_data_df(pd.DataFrame({"year": [1, 2], "hare": [1, 2], "lynx": [1, 2]}))

    with pytest.raises(ValueError):
        validate_real_data_df(pd.DataFrame({"year": [1, 2, 3, 4, 5], "hare": [1, 0, 3, 4, 5], "lynx": [1, 2, 3, 4, 5]}))


def test_fit_lotka_volterra_uncertainty_and_holdout():
    df = load_real_data()
    fit = fit_lotka_volterra(df, n_starts=20, seed=0)
    assert fit.metrics["hare"]["r2"] > 0.90
    assert fit.metrics["lynx"]["r2"] > 0.90
    assert fit.aic is not None and fit.bic is not None
    assert fit.residuals is not None and len(fit.residuals["hare"]) == len(df)
    assert fit.param_ci is not None

    for k, val in fit.params.items():
        lo, hi = fit.param_ci[k]
        assert lo <= val <= hi

    t_eval = np.linspace(0, 20, 50)
    band = prediction_confidence_band(fit, t_eval, n_samples=20, seed=1)
    assert band["hare_low"].shape == (50,)
    assert (band["hare_low"] <= band["hare_high"]).all()
    assert (band["lynx_low"] <= band["lynx_high"]).all()

    ho = holdout_check(df, n_train=13, n_starts=15, seed=0)
    assert ho["hare"]["rmse"] < ho["hare"]["rmse_mean_baseline"]
    assert ho["lynx"]["rmse"] < ho["lynx"]["rmse_mean_baseline"]


def test_fit_rosenzweig_macarthur_real_data():
    df = load_real_data()
    fit_rm = fit_rosenzweig_macarthur(df, n_starts=15, seed=0)
    assert fit_rm.model_name == "Rosenzweig-MacArthur"
    assert fit_rm.metrics["hare"]["r2"] > 0.80
    assert fit_rm.aic is not None and fit_rm.bic is not None
