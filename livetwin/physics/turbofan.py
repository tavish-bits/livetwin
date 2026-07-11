"""Turbofan twin core v0.1: physics-structured gray-box (hybrid decision).

Per plan section 5.2 and the July 2026 hybrid decision: the in-loop twin is a
fast physics-STRUCTURED model; a full 0D thermodynamic solve (pyCycle) is the
offline validation path, not the in-loop core.

Structure (the physics):
    y_i(k) = g_i(W_k) + s_i * delta(k) + d_i(W_k) + noise
  - g_i(W): per-unit operating-point map over flight condition
            W = [alt, Mach, TRA, T2], calibrated during COMMISSIONING
            (early healthy flights of the tracked unit) -- captures
            unit-to-unit manufacturing scatter.
  - s_i:    fleet-level sensitivity of sensor i to the health parameter
            delta = HPT efficiency modifier, calibrated LEAVE-ONE-UNIT-OUT
            on the remaining instrumented units (never the tracked unit).
  - d_i(W): online discrepancy channel (frozen unless attribution reopens
            it) absorbing model-form error in g.
  - delta:  hidden health state tracked online by the sync engine.

The gray-box claim is honest: the *structure* (separable operating-point map,
slow scalar health state entering linearly, per-sensor model error) is the
physics; parameter values are calibrated. Sensitivity signs/magnitudes are
physically interpretable (HPT eff loss -> T48/T50 up, Nc down, Wf up).
"""

from dataclasses import dataclass

import numpy as np

# online sensor subset (fan-side pressures carry no core-fault signal)
SENSORS = ["T24", "T30", "T48", "T50", "Ps30", "P40", "Nc", "Wf"]
SENSOR_IDX = [0, 1, 2, 3, 8, 9, 12, 13]      # indices into X_s columns
HEALTH_IDX = 6                                # HPT_eff_mod in T columns


def features(W):
    """Operating-point feature map phi(W); W is [N,4] = alt, Mach, TRA, T2."""
    W = np.atleast_2d(W)
    alt, mach, tra, t2 = W[:, 0], W[:, 1], W[:, 2], W[:, 3]
    return np.column_stack([
        np.ones(len(W)), alt, mach, tra, t2,
        alt * mach, mach * tra, tra * t2, alt * tra,
        alt**2, mach**2, tra**2, t2**2,
    ])


@dataclass
class TwinCalibration:
    unit: int
    g_coef: np.ndarray       # [F, M] operating-point map coefficients
    s: np.ndarray            # [M] linear health sensitivities (per sensor)
    s2: np.ndarray           # [M] quadratic sensitivities (response is
                             #     superlinear in |delta| on C-MAPSS physics)
    scale_scatter: float     # relative fleet spread of sensitivity scale
    sigma: np.ndarray        # [M] commissioning residual std (-> R_i)
    n_commission: int        # commissioning steps used

    def s_eff(self, delta):
        """Local sensitivity ds/ddelta at the current health estimate."""
        return self.s + 2.0 * self.s2 * delta

    def health_term(self, delta):
        return self.s * delta + self.s2 * delta * delta


def fit_operating_map(ud, n_flights=10, ridge=1e-6):
    """Per-unit commissioning fit of g_i(W) on early (healthy) flights."""
    mask = ud.cycle <= n_flights
    phi = features(ud.w[mask])
    Y = ud.x_s[mask][:, SENSOR_IDX]
    A = phi.T @ phi + ridge * len(phi) * np.eye(phi.shape[1])
    g_coef = np.linalg.solve(A, phi.T @ Y)
    resid = Y - phi @ g_coef
    return g_coef, resid.std(axis=0), int(mask.sum())


def _flight_means(ud, g_coef):
    """Per-flight mean residual [F, M] and mean true delta [F]."""
    resid = ud.x_s[:, SENSOR_IDX] - features(ud.w) @ g_coef
    delta = ud.theta[:, HEALTH_IDX]
    flights = np.unique(ud.cycle)
    r_f = np.array([resid[ud.cycle == c].mean(axis=0) for c in flights])
    d_f = np.array([delta[ud.cycle == c].mean() for c in flights])
    return r_f, d_f


def fit_sensitivities(cal_units, n_flights=10, ridge=1e-6):
    """Fleet-level sensitivities by DIFFERENCE regression.

    Level regression of residuals on delta is confounded: slow model/baseline
    drift co-evolves with degradation over life and inflates |s| (which then
    biases every tracked unit toward under-estimated degradation). Regressing
    flight-to-flight DIFFERENCES  Delta r = s1*Delta d + s2*Delta(d^2)
    cancels additive drift. Uses calibration units' hidden truth OFFLINE
    (instrumented reference fleet); the tracked unit is never in this pool.

    Returns (s1, s2, scale_scatter): scale_scatter is the relative spread of
    per-unit sensitivity scales across the fleet -- the irreducible
    unit-to-unit heterogeneity, used as an uncertainty floor by the tracker.
    """
    dR_all, dd_all, per_unit_scale = [], [], []
    for ud in cal_units:
        g_coef, _, _ = fit_operating_map(ud, n_flights, ridge)
        r_f, d_f = _flight_means(ud, g_coef)
        dR = np.diff(r_f, axis=0)
        dd = np.diff(d_f)
        dd2 = np.diff(d_f * d_f)
        keep = np.abs(dd) > 1e-5          # informative pairs only
        dR_all.append(dR[keep])
        dd_all.append(np.column_stack([dd[keep], dd2[keep]]))
    X = np.vstack(dd_all)
    Y = np.vstack(dR_all)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)   # [2, M]
    s1, s2 = coef[0], coef[1]

    # per-unit scale factor along the fleet direction -> heterogeneity
    for Xu, Yu in zip(dd_all, dR_all):
        pred = Xu @ coef                            # fleet-predicted diffs
        num = float((Yu * pred).sum())
        den = float((pred * pred).sum())
        if den > 0:
            per_unit_scale.append(num / den)
    scale_scatter = float(np.std(per_unit_scale)) if len(per_unit_scale) > 1         else 0.1
    return s1, s2, scale_scatter


def calibrate(tracked, cal_units, n_flights=10):
    """Full twin calibration for one tracked unit (LOUO)."""
    g_coef, sigma, n_comm = fit_operating_map(tracked, n_flights)
    s, s2, scale_scatter = fit_sensitivities(cal_units, n_flights)
    return TwinCalibration(unit=tracked.unit, g_coef=g_coef, s=s, s2=s2,
                           scale_scatter=scale_scatter,
                           sigma=sigma, n_commission=n_comm)


def predict(cal, W, delta=0.0, d_hat=None):
    """Twin forward model: sensor predictions at condition W, health delta."""
    y = features(W) @ cal.g_coef + np.outer(
        np.ones(np.atleast_2d(W).shape[0]), cal.health_term(delta))
    if d_hat is not None:
        y = y + d_hat
    return y
