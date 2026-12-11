"""Tests del análisis preliminar con datos sintéticos de propiedades conocidas."""

import math

import numpy as np
import pytest

from tcgaknn import analisis as an


def _subspace(n=1500, d=3, D=60, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, d)) @ rng.standard_normal((d, D))).astype(np.float32)


def test_intrinsic_dimension_of_linear_subspace():
    X = _subspace()
    D2 = an.sq_dists(X, X)
    assert an.twonn(D2) == pytest.approx(3, abs=0.6)
    assert an.levina_bickel(D2, k=10) == pytest.approx(3, abs=0.6)


def test_pca_spectrum_rank_and_participation_ratio():
    X = _subspace(n=400, d=5, D=80)
    ev = an.pca_spectrum(X)
    assert an.components_for(ev)["95%"] <= 5
    assert 1 <= an.participation_ratio(ev) <= 5 + 1e-6


def test_rp_distortion_matches_jl_theory():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((300, 500)), rng.standard_normal((300, 500))
    out = an.rp_distortion(A.astype(np.float32), B.astype(np.float32), ks=[64, 256], seeds=[0, 1])
    for r in out:
        assert r["media"] == pytest.approx(1, abs=0.05)
        assert r["de"] == pytest.approx(r["de_teoria"], rel=0.25)
    assert out[1]["de"] < out[0]["de"]


def test_simhash_angle_error_matches_binomial_theory():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((300, 200)).astype(np.float32)
    B = (A + rng.standard_normal((300, 200)).astype(np.float32))
    r = an.simhash_angle_error(A, B, bits=[256], seeds=[0, 1])[0]
    assert r["de_error_rad"] == pytest.approx(r["de_teoria_rad"], rel=0.3)


def test_p_collision_reproduces_paper_values():
    assert an.p_collision(1, 4, p=2) == pytest.approx(0.801, abs=1e-3)
    assert an.p_collision(1, 4, p=1) == pytest.approx(0.619, abs=1e-3)
    assert an.e2lsh_params(1, 2, 4, n=1000)["rho"] == pytest.approx(0.449, abs=1e-3)


def test_fit_transform_uses_only_given_patients_and_imputes():
    rng = np.random.default_rng(3)
    X = rng.gamma(2, 50, size=(30, 40)).astype(np.float32)  # genes × pacientes
    X[0, :] = 7.0                                            # gen sin variación
    X[1, 35] = np.nan
    fit = np.arange(30)
    Z, info = an.fit_transform(X, fit)
    assert info["genes_usados"] == 29
    assert np.isfinite(Z).all()
    X2 = X.copy()
    X2[5, 38] = 1e6                                           # cambia un paciente fuera del ajuste
    Z2, _ = an.fit_transform(X2, fit)
    np.testing.assert_allclose(Z[:30], Z2[:30], rtol=1e-6)


def test_distance_profile_concentrated_vs_spread():
    rng = np.random.default_rng(4)
    spread = an.distance_profile(np.sqrt(an.sq_dists(*(rng.standard_normal((50, 2)),) * 2)) + np.eye(50) * 1e9)
    conc = an.distance_profile(np.sqrt(an.sq_dists(*(rng.standard_normal((50, 2000)),) * 2)) + np.eye(50) * 1e9)
    assert conc["c_efectivo"]["q50"] < spread["c_efectivo"]["q50"]
    assert conc["c_efectivo"]["q50"] < 1.2


def test_query_sample_is_stratified():
    y = np.array(["A"] * 100 + ["B"] * 10 + ["C"] * 3)
    q = an.query_sample(y, 30)
    counts = {t: int((y[q] == t).sum()) for t in "ABC"}
    assert counts["C"] == 2 and counts["B"] >= 2 and sum(counts.values()) >= 25
    assert len(set(q.tolist())) == q.size


def test_public_strips_private_and_nonfinite():
    assert an.public({"a": 1.0, "_x": [1], "b": math.nan, "c": np.float32(2)}) == {"a": 1.0, "b": None, "c": 2.0}
