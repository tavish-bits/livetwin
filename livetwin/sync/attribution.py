"""Drift detection and attribution from the innovation sequence.

Detection: two-sided CUSUM on normalized innovations. On trigger, the monitor
enters a short DIAGNOSIS window: it collects fresh post-trigger samples
(covering the full duty cycle: pulses AND rests) before classifying, so the
attribution regression sees enough input excitation to separate hypotheses.

Attribution, physically motivated for the battery testbed:
  regime shift in the KNOWN input statistics  -> REGIME_CHANGE (own detector)
  innovation ~ slope * I   (residual dR0*I)   -> ASSET_FAULT
  innovation ~ const bias  (I-independent)    -> SENSOR_FAULT
  innovation structured in SOC, no step shape -> MODEL_INADEQUACY

Each label triggers a different response in the sync engine (the anti-drift
mechanism of WP2): boost health process noise / distrust sensor / adapt the
discrepancy channel faster / no-op.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Alarm:
    step: int          # CUSUM trigger step (detection time)
    label: str
    stat: float
    detail: str


class DriftMonitor:
    def __init__(self, k=0.75, h=40.0, warmup=2500, diag_len=120,
                 alarm_cooldown=600, regime_window=240, regime_cooldown=1200,
                 rest_current=0.2, k_rest=0.75, h_rest=18.0):
        self.k, self.h = k, h
        self.gp = 0.0
        self.gm = 0.0
        # rest-step CUSUM: at |I|~0 the R0*I signature vanishes, so this
        # channel is sensitive to sensor bias / OCV inadequacy while being
        # blind to resistance faults -- catches small biases the main CUSUM
        # misses once adaptive health states start absorbing them.
        self.rest_current = rest_current
        self.k_rest, self.h_rest = k_rest, h_rest
        self.rp = 0.0
        self.rm = 0.0
        self.warmup = warmup
        self.diag_len = diag_len
        # diagnosis state
        self._diag = None          # dict(trigger, stat, nu[], i[], soc[])
        # independent regime detector on the KNOWN input (not on innovations)
        self.i_recent = deque(maxlen=regime_window)
        self.i_baseline_rms = None
        self._regime_cooldown = regime_cooldown
        self._regime_quiet = 0
        self._alarm_cooldown = alarm_cooldown
        self._last_alarm = -10**9
        self.alarms = []

    @property
    def diagnosing(self):
        return self._diag is not None

    def reset_cusum(self):
        self.gp = self.gm = 0.0
        self.rp = self.rm = 0.0

    # ------------------------------------------------------------ regime check

    def _regime_check(self, k, current):
        """Input-statistics shift detector; runs regardless of innovations."""
        self.i_recent.append(current)
        self._regime_quiet = max(0, self._regime_quiet - 1)
        if len(self.i_recent) < self.i_recent.maxlen:
            return None
        rms_now = float(np.sqrt(np.mean(np.array(self.i_recent) ** 2)))
        if self.i_baseline_rms is None:
            self.i_baseline_rms = rms_now
            return None
        if self._regime_quiet == 0 and abs(rms_now - self.i_baseline_rms) \
                / max(self.i_baseline_rms, 1e-6) > 0.30:
            alarm = Alarm(step=k, label="regime_change", stat=0.0,
                          detail=f"input RMS shifted "
                                 f"{self.i_baseline_rms:.2f}->{rms_now:.2f} A")
            self.alarms.append(alarm)
            self.i_baseline_rms = rms_now
            self._regime_quiet = self._regime_cooldown
            self._diag = None
            self.reset_cusum()   # transient innovations from the switch are benign
            return alarm
        # slow baseline adaptation
        self.i_baseline_rms = 0.999 * self.i_baseline_rms + 0.001 * rms_now
        return None

    # ------------------------------------------------------------------- step

    def step(self, k, nu, S, current, soc):
        """Feed one innovation; returns an Alarm or None."""
        regime = self._regime_check(k, current)
        if regime is not None:
            return regime if k >= self.warmup else None

        if k < self.warmup:          # commissioning: no innovation alarms
            self.reset_cusum()
            return None

        # diagnosis in progress: collect fresh samples, then classify
        if self._diag is not None:
            d = self._diag
            d["nu"].append(nu); d["i"].append(current); d["soc"].append(soc)
            if len(d["nu"]) >= self.diag_len:
                label, detail = self._classify(
                    np.array(d["nu"]), np.array(d["i"]), np.array(d["soc"]))
                alarm = Alarm(step=d["trigger"], label=label,
                              stat=d["stat"], detail=detail)
                self.alarms.append(alarm)
                self._last_alarm = k
                self._diag = None
                self.reset_cusum()
                return alarm
            return None

        e = nu / np.sqrt(max(S, 1e-12))
        self.gp = max(0.0, self.gp + e - self.k)
        self.gm = max(0.0, self.gm - e - self.k)
        if abs(current) < self.rest_current:
            self.rp = max(0.0, self.rp + e - self.k_rest)
            self.rm = max(0.0, self.rm - e - self.k_rest)
        stat = max(self.gp, self.gm, self.rp, self.rm)

        if stat > self.h or max(self.rp, self.rm) > self.h_rest:
            if k - self._last_alarm >= self._alarm_cooldown:
                self._diag = {"trigger": k, "stat": stat,
                              "nu": [], "i": [], "soc": []}
            self.reset_cusum()   # either diagnosing now or in cooldown
        return None

    # --------------------------------------------------------------- classify

    def _classify(self, nu, cur, soc):
        # regress innovation on [1, I]
        A = np.column_stack([np.ones_like(cur), cur])
        (b, m), *_ = np.linalg.lstsq(A, nu, rcond=None)
        slope_effect = abs(m) * (cur.max() - cur.min())
        bias_effect = abs(b)

        if slope_effect > 1.5 * bias_effect and slope_effect > 2e-3:
            return "asset_fault", (
                f"innovation tracks current (dR0~{m*1e3:+.1f} mOhm)")
        if bias_effect > 1.5 * slope_effect and bias_effect > 2e-3:
            return "sensor_fault", (
                f"current-independent bias {b*1e3:+.1f} mV")

        # structured in SOC without input dependence -> model inadequacy
        if np.std(soc) > 1e-3:
            r = np.corrcoef(soc, nu)[0, 1]
            if abs(r) > 0.3:
                return "model_inadequacy", f"innovation-SOC correlation r={r:.2f}"

        return "asset_fault", "unclassified persistent innovation shift"
