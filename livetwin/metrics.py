"""Sync-quality benchmark metrics (the Paper 1 evaluation spec, as code).

Deliberately NOT RUL accuracy (saturated metric). Instead:
  1. hidden-health tracking RMSE   (can the twin see the true Q / R0?)
  2. predictive-interval coverage  (is the twin honest about uncertainty?)
  3. drift-detection delay         (how fast are injected events noticed?)
  4. false-alarm rate              (does it cry wolf?)
  5. attribution accuracy          (are events labelled correctly?)
"""

import numpy as np

Z90 = 1.6449  # two-sided 90% normal quantile


def health_rmse(est, truth, burn_in=0):
    est, truth = np.asarray(est)[burn_in:], np.asarray(truth)[burn_in:]
    return float(np.sqrt(np.mean((est - truth) ** 2)))


def interval_coverage(est, std, truth, burn_in=0, z=Z90):
    est = np.asarray(est)[burn_in:]
    std = np.asarray(std)[burn_in:]
    truth = np.asarray(truth)[burn_in:]
    if np.all(np.isnan(std)):
        return float("nan")
    inside = np.abs(truth - est) <= z * std
    return float(np.mean(inside))


def detection_delay(alarms, event, dt, match_labels, horizon_steps=1200):
    """Steps from event injection to first correctly-labelled alarm, in seconds.

    Returns (delay_s, matched_alarm_step) or (None, None) if missed.
    """
    for a in alarms:
        if (
            event.step_start <= a.step <= event.step_start + horizon_steps
            and a.label in match_labels
        ):
            return (a.step - event.step_start) * dt, a.step
    return None, None


def false_alarm_rate(alarms, events, n_steps, dt, guard_steps=1200):
    """Alarms outside any [event_start, event_start + guard] window, per hour."""
    windows = [(e.step_start, e.step_start + guard_steps) for e in events]
    fa = [
        a for a in alarms
        if not any(lo <= a.step <= hi for lo, hi in windows)
    ]
    hours = n_steps * dt / 3600.0
    return len(fa) / hours, fa


def _mean_width(stds, scale=1.0):
    stds = np.asarray(stds)
    if len(stds) == 0 or np.all(np.isnan(stds)):
        return float("nan")
    return float(2 * Z90 * np.nanmean(stds)) * scale


def evaluate(hist, alarms, sim, dt, burn_in=1000):
    """Full benchmark card for one method run."""
    late = min(3000, len(sim.t) // 4)
    out = {
        "rmse_Q_Ah": health_rmse(hist["Q"], sim.Q, burn_in),
        "rmse_R0_mOhm": health_rmse(hist["R0"], sim.R0, burn_in) * 1e3,
        "bias_Q_late_Ah": float(np.mean(hist["Q"][-late:] - sim.Q[-late:])),
        "bias_R0_late_mOhm": float(np.mean(hist["R0"][-late:] - sim.R0[-late:])) * 1e3,
        "coverage90_Q": interval_coverage(hist["Q"], hist["Q_std"], sim.Q, burn_in),
        "coverage90_R0": interval_coverage(hist["R0"], hist["R0_std"], sim.R0, burn_in),
        "width90_Q_Ah": _mean_width(hist["Q_std"][burn_in:]),
        "width90_R0_mOhm": _mean_width(hist["R0_std"][burn_in:], scale=1e3),
    }
    label_map = {
        "asset_fault": {"asset_fault"},
        "sensor_fault": {"sensor_fault"},
        "regime_change": {"regime_change"},
    }
    for ev in sim.events:
        delay, _ = detection_delay(alarms, ev, dt, label_map[ev.kind])
        out[f"detect_{ev.kind}_delay_s"] = delay
    far, fa = false_alarm_rate(alarms, sim.events, len(sim.t), dt)
    out["false_alarms_per_hour"] = far
    out["n_false_alarms"] = len(fa)
    out["n_alarms_total"] = len(alarms)
    return out
