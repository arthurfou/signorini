"""Experiments E1-E4: short runs give the expected phenomena and plot."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from experiments import e1_sliding, e2_diagonal, e3_internal_forces, e4_conditioning
from experiments import make_figures as mf
from experiments.common import load, save


def test_e1_ccp_bounces_ncp_does_not():
    data = e1_sliding.run(duration=0.2)
    assert np.abs(data["ncp.pgs"]["z"]).max() < 1e-9
    assert data["ccp.pgs"]["z"].max() > 1e-2
    np.testing.assert_allclose(data["ncp.pgs"]["energy"], data["analytic"]["energy"], atol=1e-4)
    mf.plot_e1_height_energy(data)


def test_e1_levitation_law():
    data = e1_sliding.run_levitation_law(dts=[5e-4, 2e-3], v0s=[1.0, 2.0])
    np.testing.assert_allclose(data["separation"], data["predicted"], rtol=1e-3)  # Anitescu, per step
    ratio = data["mean_height"][1] / data["mean_height"][0]
    np.testing.assert_allclose(ratio, 1.0, rtol=0.1)  # no dt dependence of the bounce height
    mf.plot_e1_levitation_law(data)


def test_e2_pyramid_deviates():
    data = e2_diagonal.run()
    angle = {name: np.degrees(np.arctan2(data[name]["y"][-1], data[name]["x"][-1]))
             for name in ("ncp.pgs", "lcp.pgs", "lcp.pgs8")}
    np.testing.assert_allclose(angle["ncp.pgs"], 30.0, atol=1e-3)
    assert angle["lcp.pgs"] < 25.0 and abs(angle["lcp.pgs8"] - 30.0) < abs(angle["lcp.pgs"] - 30.0)
    np.testing.assert_allclose(data["lcp.pgs"]["angle"][0], 15.0, atol=0.5)
    mf.plot_e2_trajectories(data)


def test_e3_internal_forces_only_for_per_contact_solvers():
    data = e3_internal_forces.run(duration=0.15, solvers=["ncp.pgs", "ccp.admm"])
    assert np.abs(data["ncp.pgs"]["lam_y"]).max() > 1e-4
    assert np.abs(data["ccp.admm"]["lam_y"]).max() < 1e-8
    mf.plot_e3_internal_forces(data)


def test_e4_pgs_stalls_admm_converges():
    data = e4_conditioning.run(max_iter=2000)
    assert not data["ncp.pgs"]["converged"] and data["ncp.pgs"]["residual"][-1] > 1e-4
    assert data["ccp.admm"]["converged"]
    np.testing.assert_allclose(data["ccp.admm"]["lam_normal"], data["exact_lam_normal"], rtol=1e-5)
    mf.plot_e4_convergence(data)
    sweep = e4_conditioning.run_mass_ratio_sweep(ratios=[1.0, 1e6], max_iter=2000)
    mf.plot_e4_mass_ratio(sweep)


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    import experiments.common as common

    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path)
    data = {"a": {"x": np.arange(3)}, "b": 2.0}
    save("roundtrip", data, {"p": 1})
    loaded, params = load("roundtrip")
    np.testing.assert_array_equal(loaded["a"]["x"], [0, 1, 2])
    assert float(loaded["b"]) == 2.0 and params == {"p": 1}
