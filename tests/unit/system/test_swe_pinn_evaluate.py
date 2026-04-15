import numpy as np
import pytest

from algorithms.swe_pinn.data.tidal_generator import TidalCurrentGenerator, TidalRegionConfig
from algorithms.swe_pinn.evaluate_pinn import (
    baseline_gp_spatiotemporal,
    baseline_harmonic_interp,
    build_training_observations,
    prepare_gp_baseline,
    prepare_harmonic_baseline,
)


@pytest.fixture
def tidal_setup():
    config = TidalRegionConfig.make_strait_scenario(max_velocity=1.2, n_buoys=3, seed=42)
    generator = TidalCurrentGenerator(config, spatial_variation=True, seed=42)
    train_obs = build_training_observations(
        generator,
        train_hours=40.0,
        total_hours=50.0,
        noise_std=0.0,
    )
    return config, generator, train_obs


@pytest.mark.unit
def test_harmonic_baseline_recovers_clean_buoy_signals(tidal_setup):
    config, generator, train_obs = tidal_setup
    harmonic_model = prepare_harmonic_baseline(
        train_obs, config.buoy_positions, config.constituents
    )

    x_eval = config.buoy_positions[:, 0]
    y_eval = config.buoy_positions[:, 1]
    t_eval = 45.0

    u_pred, v_pred = baseline_harmonic_interp(harmonic_model, config.buoy_positions, x_eval, y_eval, t_eval)
    u_true, v_true = generator.get_velocity(x_eval, y_eval, t_eval)

    rmse = np.sqrt(np.mean((u_pred - u_true) ** 2 + (v_pred - v_true) ** 2))
    assert rmse < 1e-5


@pytest.mark.unit
def test_gp_baseline_returns_finite_predictions(tidal_setup):
    config, _, train_obs = tidal_setup
    gp_model = prepare_gp_baseline(
        train_obs,
        x_scale=config.x_max,
        y_scale=config.y_max,
        t_scale=50.0,
    )

    x_eval = np.linspace(config.x_min, config.x_max, 7)
    y_eval = np.linspace(config.y_min, config.y_max, 7)
    u_pred, v_pred = baseline_gp_spatiotemporal(gp_model, x_eval, y_eval, t_eval=45.0)

    assert u_pred.shape == x_eval.shape
    assert v_pred.shape == y_eval.shape
    assert np.isfinite(u_pred).all()
    assert np.isfinite(v_pred).all()
