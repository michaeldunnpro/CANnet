"""Contrast-mechanism models: the defect I-V D(V) predicted from the surface I-V S(V).

All currents are signed nA in the analysis frame ``I_nA = I_raw_nA - adopted offset`` (the
adopted offset is 0 by the user's decision, so this is raw current; see docs/contract.md).
Biases are V.
``S`` is any callable mapping an array of biases to surface current (for example
``defect_iv.simulate.default_surface_iv()`` or ``surface_iv_from_table(rows)``).

    M0:     D = S(V)                       null: no difference
    M1:     D = T * S(V)                   transmission, 0 < T <= 5
    M2:     D = S(V - dV)                  rigid shift, |dV| <= 1 V
    M3:     D = S(alpha * V)               lever arm, 0 < alpha <= 1.5
    M1+M2:  D = T * S(V - dV)
    M1+M3:  D = T * S(alpha * V)

Notes for users of these forms (Wave 2):

* Parameters a model does not use are ignored (``predict("M1", S, V, dV_V=0.3)`` is
  ``T * S(V)``). Use ``PARAMS[model]`` for the free parameters and ``n_params`` for BIC.
* M2 and M3 evaluate S away from the measured biases: ``s_argument`` gives the biases at
  which S is needed, so a fit can drop points where S would be extrapolated.
* M2 at V = 0 predicts D(0) = S(-dV), which is not zero unless S(-dV) happens to vanish:
  a rigid shift implies current at zero bias, unphysical for a passive junction. Report it.
  (Without offset correction S(0) itself is about -0.02 nA, and M1 then predicts a contrast
  (T - 1) S(0) at 0 V too; compare the M2 value with S(0), not with 0.)
* Degeneracies: for a power law S = c |V|^p sign(V), M3 with alpha equals M1 with
  T = alpha**p; for an exponential S = c exp(k V), M2 with dV equals M1 with T = exp(-k dV).

Every parameter may be an array; it broadcasts against V (this is how the radial profiles
``T(r)``, ``dV(r)``, ``alpha(r)`` are rendered per pixel).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

MODELS = ("M0", "M1", "M2", "M3", "M1+M2", "M1+M3")
BOUNDS = {"T": (0.0, 5.0), "dV_V": (-1.0, 1.0), "alpha": (0.0, 1.5)}
PARAMS = {"M0": (), "M1": ("T",), "M2": ("dV_V",), "M3": ("alpha",),
          "M1+M2": ("T", "dV_V"), "M1+M3": ("T", "alpha")}
NEUTRAL = {"T": 1.0, "dV_V": 0.0, "alpha": 1.0}  # parameter values at which a model reduces to M0


def n_params(model: str) -> int:
    """Number of free parameters of a model (for BIC)."""
    return len(PARAMS[_check(model)])


def _check(model: str) -> str:
    if model not in PARAMS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    return model


def uses(model: str, param: str) -> bool:
    return param in PARAMS[_check(model)]


def s_argument(model: str, V, *, dV_V=0.0, alpha=1.0) -> np.ndarray:
    """Biases (V) at which ``predict`` evaluates S: V, V - dV or alpha * V."""
    V = np.asarray(V, dtype=float)
    _check(model)
    if uses(model, "dV_V"):
        return V - np.asarray(dV_V, dtype=float)
    if uses(model, "alpha"):
        return np.asarray(alpha, dtype=float) * V
    return V


def predict(model: str, S: Callable, V, *, T=1.0, dV_V=0.0, alpha=1.0) -> np.ndarray:
    """Defect current D(V) in nA (signed, analysis frame) under ``model``.

    ``S`` maps biases (array, V) to surface current (nA). Parameters not used by the model
    are ignored. All arguments broadcast against each other.
    """
    _check(model)
    V = np.asarray(V, dtype=float)
    x = s_argument(model, V, dV_V=dV_V, alpha=alpha)
    D = np.asarray(S(x), dtype=float)
    if uses(model, "T"):
        D = np.asarray(T, dtype=float) * D
    return D


# --------------------------------------------------------------------------
# Radial parameter profiles (spatial model)
# --------------------------------------------------------------------------

def profile_g(r_nm, sigma_nm) -> np.ndarray:
    """g(r) = exp(-r^2 / (2 sigma^2)): 1 at the defect centre, 0 far away."""
    r = np.asarray(r_nm, dtype=float)
    return np.exp(-0.5 * (r / np.asarray(sigma_nm, dtype=float)) ** 2)


def radial_params(r_nm, sigma_nm, *, T=1.0, dV_V=0.0, alpha=1.0) -> dict:
    """Core parameters spread over radius: p(r) = p_bulk + (p_core - p_bulk) g(r).

    Returns {"T": 1 + (T - 1) g, "dV_V": dV g, "alpha": 1 + (alpha - 1) g}, arrays shaped
    like ``r_nm``. Far from the defect every parameter is neutral (M0).
    """
    g = profile_g(r_nm, sigma_nm)
    return {"T": 1.0 + (T - 1.0) * g, "dV_V": dV_V * g, "alpha": 1.0 + (alpha - 1.0) * g}


def predict_radial(model: str, S: Callable, V, r_nm, sigma_nm, *, T=1.0, dV_V=0.0,
                   alpha=1.0) -> np.ndarray:
    """Current (nA) at distance ``r_nm`` from a defect centre with core parameters T, dV, alpha.

    ``V`` and ``r_nm`` broadcast (e.g. V[:, None] and r[None, :] give an [bias, radius] map).
    """
    p = radial_params(r_nm, sigma_nm, T=T, dV_V=dV_V, alpha=alpha)
    return predict(model, S, V, T=p["T"], dV_V=p["dV_V"], alpha=p["alpha"])
