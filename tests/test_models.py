"""Mechanism models: identities, degeneracies and the M2 zero-bias current."""
import numpy as np
import pytest

from defect_iv import models as mdl

V = np.round(np.arange(-2.0, 2.0001, 0.1), 10)


def power_law(p=2.5, c=0.7):
    return lambda v: c * np.sign(v) * np.abs(v) ** p


def exponential(k=3.0, c=0.05):
    return lambda v: c * np.exp(k * np.asarray(v))


def test_contract_constants():
    assert mdl.MODELS == ("M0", "M1", "M2", "M3", "M1+M2", "M1+M3")
    assert mdl.BOUNDS == {"T": (0, 5), "dV_V": (-1, 1), "alpha": (0, 1.5)}
    assert [mdl.n_params(m) for m in mdl.MODELS] == [0, 1, 1, 1, 2, 2]


def test_m0_is_identity():
    S = power_law()
    assert np.array_equal(mdl.predict("M0", S, V, T=3.0, dV_V=0.4, alpha=0.5), S(V))


def test_forms():
    S = exponential()
    assert np.allclose(mdl.predict("M1", S, V, T=0.4), 0.4 * S(V))
    assert np.allclose(mdl.predict("M2", S, V, dV_V=0.3), S(V - 0.3))
    assert np.allclose(mdl.predict("M3", S, V, alpha=0.8), S(0.8 * V))
    assert np.allclose(mdl.predict("M1+M2", S, V, T=2.0, dV_V=-0.2), 2.0 * S(V + 0.2))
    assert np.allclose(mdl.predict("M1+M3", S, V, T=0.5, alpha=1.2), 0.5 * S(1.2 * V))


def test_power_law_makes_m1_and_m3_identical():
    p, alpha = 2.5, 0.8
    S = power_law(p)
    assert np.allclose(mdl.predict("M3", S, V, alpha=alpha), mdl.predict("M1", S, V, T=alpha ** p))


def test_exponential_makes_m1_and_m2_identical():
    k, dV = 3.0, 0.25
    S = exponential(k)
    assert np.allclose(mdl.predict("M2", S, V, dV_V=dV), mdl.predict("M1", S, V, T=np.exp(-k * dV)))


def test_m2_predicts_current_at_zero_bias():
    """A rigid shift gives D(0) = S(-dV): generally nonzero, unphysical for a passive junction."""
    from defect_iv.simulate import MEASURED_ZERO_BIAS_NA, default_surface_iv
    S = default_surface_iv(MEASURED_ZERO_BIAS_NA)  # zero-bias current removed: S(0) = 0
    for dV in (0.3, -0.3):
        d0 = mdl.predict("M2", S, np.array([0.0]), dV_V=dV)[0]
        assert d0 == pytest.approx(S(-dV))
        assert abs(d0) > 0.005  # nA; S(0) itself is ~0
    assert abs(mdl.predict("M1", S, np.array([0.0]), T=3.0)[0]) < 1e-3
    assert abs(mdl.predict("M3", S, np.array([0.0]), alpha=0.5)[0]) < 1e-3


def test_s_argument_and_unknown_model():
    assert np.allclose(mdl.s_argument("M1+M2", V, dV_V=0.5), V - 0.5)
    assert np.allclose(mdl.s_argument("M3", V, alpha=1.5), 1.5 * V)
    assert np.allclose(mdl.s_argument("M1", V, dV_V=0.5, alpha=1.5), V)
    with pytest.raises(ValueError):
        mdl.predict("M4", np.sin, V)


def test_radial_profiles():
    r = np.array([0.0, 4.0, 100.0])
    p = mdl.radial_params(r, 4.0, T=0.4, dV_V=0.3, alpha=0.7)
    g = np.exp(-0.5)
    assert np.allclose(p["T"], [0.4, 1 - 0.6 * g, 1.0])
    assert np.allclose(p["dV_V"], [0.3, 0.3 * g, 0.0])
    assert np.allclose(p["alpha"], [0.7, 1 - 0.3 * g, 1.0])
    S = exponential()
    m = mdl.predict_radial("M1+M2", S, V[:, None], r[None, :], 4.0, T=0.4, dV_V=0.3)
    assert m.shape == (len(V), len(r))
    assert np.allclose(m[:, 0], 0.4 * S(V - 0.3)) and np.allclose(m[:, 2], S(V))
