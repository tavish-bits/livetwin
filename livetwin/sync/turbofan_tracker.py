"""Turbofan sync engine: scalar health state, vector sensor measurements.

Two-timescale design (real-data lesson: within-flight residuals are strongly
autocorrelated, so per-step health updates are overconfident):

  PER STEP   -- innovations against the twin prediction feed per-sensor
                CUSUMs (sensor-fault detection within a flight) with a
                quarantined diagnosis window.
  PER FLIGHT -- one Kalman update of the health state delta using the
                flight-mean innovation vector, with flight-level noise
                calibrated from commissioning flight-to-flight scatter.
                Flight-level projection CUSUM detects asset drift / onset;
                attribution is direction-based (innovation pattern vs the
                fleet-calibrated sensitivity signature).

Responses: asset -> boost health process noise; sensor -> down-weight that
sensor; inadequacy -> reopen per-sensor discrepancy channel (RLS on
operating-point features) for a bounded window.
"""

from dataclasses import dataclass, field

import numpy as np

from ..physics.turbofan import SENSORS, features


@dataclass
class Alarm:
    step: int
    flight: int
    label: str
    detail: str


@dataclass
class TrackHistory:
    # flight-level (one row per flight)
    flight: list = field(default_factory=list)
    step_end: list = field(default_factory=list)
    delta: list = field(default_factory=list)
    delta_std: list = field(default_factory=list)
    delta_std_filter: list = field(default_factory=list)
    proj: list = field(default_factory=list)
    mode: list = field(default_factory=list)

    def asarrays(self):
        return {k: np.array(v) for k, v in self.__dict__.items()}


class TurbofanTracker:
    RESPONSE_FLIGHTS = 6
    HEALTH_BOOST = 25.0
    SENSOR_R_INFLATE = 1e6
    DIAG_LEN = 240             # steps, sensor-fault diagnosis window
    STEP_ALARM_COOLDOWN = 2000  # steps

    def __init__(self, cal, flight_sigma, q_delta=3e-4, n_commission_flights=10,
                 use_quarantine=True, use_channel=True, use_projection=True,
                 continuous_channel=False,
                 k_flight=0.6, h_flight=6.0, h_step=200.0, asset_cos=0.75,
                 flight_alarm_cooldown=5):
        self.cal = cal
        self.M = len(cal.s)
        self.Rf = flight_sigma**2          # flight-level per-sensor variance
        self.R_step = cal.sigma**2         # step-level (for CUSUM normalization)
        self.q = q_delta**2                # per-flight random walk variance
        self.n_comm = n_commission_flights
        self.use_quarantine = use_quarantine
        self.use_channel = use_channel
        self.kf, self.hf = k_flight, h_flight
        self.h_step = h_step
        self.asset_cos = asset_cos

        self.delta = 0.0
        self.P = 1e-8
        # flight-level asset CUSUM
        self.gp = self.gm = 0.0
        # step-level per-sensor CUSUMs
        self.sp = np.zeros(self.M)
        self.sm = np.zeros(self.M)
        self._diag = None
        self._resp_label = ""
        self._resp_flights = 0
        self._r_mult = np.ones(self.M)
        self._last_step_alarm = -10**9
        self._flight_cooldown = flight_alarm_cooldown
        self._last_flight_alarm = -10**9
        self._last_asset_flight = -10**9
        self._excess = 0.0
        self._ledger_alpha = 0.05

        self.D = np.zeros((13, self.M))    # discrepancy channel coefficients
        self._P_rls = [np.eye(13) * 0.1 for _ in range(self.M)]
        self._channel_open = 0             # flights remaining open
        self.use_projection = use_projection
        self.continuous_channel = continuous_channel
        # starvation escape: if inadequacy keeps being flagged but the
        # clean-flight gate keeps denying adaptation, force one projected
        # adaptation window (the projection makes this safe for health;
        # the flags were already classified as NOT sensor/asset faults).
        self._inad_streak = 0
        self.ESCAPE_STREAK = 3

        # ---- SUBSPACE PROJECTION (identifiability guarantee) ----
        # The health estimate is corrupted exactly by the component of the
        # channel output d(W) that projects onto the health subspace
        # span{s1, s2} in the estimator metric <a,b> = a' R_f^{-1} b: the
        # flight-level inversion reads innovations through w = R_f^{-1} s_eff
        # and s_eff(delta) = s1 + 2 s2 delta lies in span{s1, s2} for every
        # delta. Constraining D so that d(W) is R_f-orthogonal to that
        # subspace for all W makes health-signal absorption structurally
        # impossible (up to calibration-direction error), independent of
        # gating policy. Cost: model error lying exactly along the health
        # direction is unabsorbable by construction and is carried by the
        # uncertainty ledger instead -- the decomposition is a commitment.
        B = np.column_stack([cal.s, cal.s2])              # [M, 2]
        Wm = np.diag(1.0 / self.Rf)
        G = B.T @ Wm @ B
        Pi = B @ np.linalg.solve(G, B.T @ Wm)             # oblique projector
        self._proj_perp = np.eye(self.M) - Pi             # (I - Pi)
        self.alarms = []
        self.hist = TrackHistory()

    @property
    def active_mode(self):
        return self._resp_label

    # -------------------------------------------------------- step-level scan

    def _step_scan(self, k, flight, nu):
        """Per-step sensor-fault detection with quarantined diagnosis."""
        if self._diag is not None:
            self._diag["nu"].append(nu)
            if len(self._diag["nu"]) >= self.DIAG_LEN:
                alarm = self._classify_step(k, flight)
                self._diag = None
                self.sp[:] = 0.0
                self.sm[:] = 0.0
                return alarm
            return None

        e = nu / np.sqrt(self.R_step * self._r_mult)
        self.sp = np.maximum(0.0, self.sp + e - 1.0)
        self.sm = np.maximum(0.0, self.sm - e - 1.0)
        if max(self.sp.max(), self.sm.max()) > self.h_step:
            if k - self._last_step_alarm >= self.STEP_ALARM_COOLDOWN:
                self._diag = {"trigger": k, "nu": []}
            self.sp[:] = 0.0
            self.sm[:] = 0.0
        return None

    def _classify_step(self, k, flight):
        m = np.mean(np.array(self._diag["nu"]), axis=0)
        mn = m / self.cal.sigma
        vn = self.cal.s / self.cal.sigma
        cos = float(mn @ vn / (np.linalg.norm(mn) * np.linalg.norm(vn) + 1e-12))
        order = np.argsort(-np.abs(mn))
        top, second = order[0], order[1]

        if abs(mn[top]) > 3.0 and abs(mn[second]) < 0.4 * abs(mn[top]):
            label, idx = "sensor_fault", top
            detail = f"single-channel bias on {SENSORS[top]} ({mn[top]:+.1f} sigma)"
            self._r_mult[idx] = self.SENSOR_R_INFLATE
            self._resp_label, self._resp_flights = label, self.RESPONSE_FLIGHTS
        elif abs(cos) > self.asset_cos:
            label = "asset_fault"
            detail = f"pattern matches health signature (cos={cos:+.2f})"
            if flight - self._last_asset_flight >= 5:
                self._resp_label, self._resp_flights = label, self.RESPONSE_FLIGHTS
                self._last_asset_flight = flight
        else:
            label = "model_inadequacy"
            detail = f"broad shift within flight (cos={cos:+.2f})"
            self._inad_streak += 1
            if self.use_channel:
                self._channel_open = self.RESPONSE_FLIGHTS
        alarm = Alarm(step=self._diag["trigger"], flight=flight,
                      label=label, detail=detail)
        self.alarms.append(alarm)
        self._last_step_alarm = k
        return alarm

    # ------------------------------------------------------ flight-level sync

    def _flight_update(self, flight, step_end, nu_mean, phi_mean, resid_mean):
        s_loc = self.cal.s_eff(self.delta)
        w = s_loc / (self.Rf * self._r_mult)
        info = float(w @ s_loc)
        proj = float(w @ nu_mean) / np.sqrt(max(info, 1e-12))
        # per-flight measurement-only health correction, in delta units:
        # captures lag and calibration-scale error directly
        e_flight = float(w @ nu_mean) / max(info, 1e-12)

        commissioned = flight > self.n_comm
        alarm = None
        if commissioned:
            # asset-drift CUSUM at flight level
            self.gp = max(0.0, self.gp + proj - self.kf)
            self.gm = max(0.0, self.gm - proj - self.kf)
            if max(self.gp, self.gm) > self.hf and \
                    flight - self._last_flight_alarm >= self._flight_cooldown:
                self._last_flight_alarm = flight
                mn = nu_mean / np.sqrt(self.Rf)
                vn = s_loc / np.sqrt(self.Rf)
                cos = float(mn @ vn /
                            (np.linalg.norm(mn) * np.linalg.norm(vn) + 1e-12))
                if abs(cos) > self.asset_cos:
                    label = "asset_fault"
                    detail = f"flight-level drift along health signature (cos={cos:+.2f})"
                    self._resp_label, self._resp_flights = label, self.RESPONSE_FLIGHTS
                else:
                    label = "model_inadequacy"
                    detail = f"flight-level drift off-signature (cos={cos:+.2f})"
                    # log only: opening the channel on flight-level drift
                    # lets it absorb slow health signal (identifiability)
                alarm = Alarm(step=step_end, flight=flight, label=label,
                              detail=detail)
                self.alarms.append(alarm)
                self.gp = self.gm = 0.0

            # Kalman update. MUTUAL EXCLUSION: while the discrepancy
            # channel is adapting, the health state is frozen (and vice
            # versa the channel is frozen by default) -- adapting both
            # simultaneously creates a delta<->D limit cycle in which each
            # absorbs the other's error (observed on DS01 unit 3).
            adapting_channel = (self.use_channel and not self.use_projection
                                and (self._channel_open > 0
                                     or self.continuous_channel))
            q = self.q * (self.HEALTH_BOOST if self._resp_label == "asset_fault"
                          else 1.0)
            if not adapting_channel:
                self.P += q
            delta_0 = self.delta          # innovations were taken at delta_0
            for i in range(self.M) if not adapting_channel else []:
                Ri = self.Rf[i] * self._r_mult[i]
                si = s_loc[i]
                S = si * si * self.P + Ri
                K = self.P * si / S
                # correct each innovation for delta movement so far
                innov = nu_mean[i] - si * (self.delta - delta_0)
                self.delta += K * innov
                self.P *= (1.0 - K * si)

            # channel adaptation at flight level (bounded window, or
            # continuous when stress-testing the projection guarantee)
            escape = self._inad_streak >= self.ESCAPE_STREAK
            adapt_now = self.use_channel and (
                self._flight_clean or escape) and (
                self.continuous_channel or self._channel_open > 0)
            if adapt_now:
                self._inad_streak = 0
                for i in range(self.M):
                    Pr = self._P_rls[i]
                    denom = 0.995 + phi_mean @ Pr @ phi_mean
                    Kr = (Pr @ phi_mean) / denom
                    self.D[:, i] += Kr * (resid_mean[i] - phi_mean @ self.D[:, i])
                    self._P_rls[i] = (Pr - np.outer(Kr, phi_mean @ Pr)) / 0.995
                if self.use_projection:
                    # project channel output out of the health subspace
                    self.D = self.D @ self._proj_perp.T
                if self._channel_open > 0:
                    self._channel_open -= 1

            # ledger: systematic delta-space error beyond the shot-noise
            # floor 1/info of a single flight's inversion
            ex = max(e_flight * e_flight - 1.0 / max(info, 1e-12), 0.0)
            self._excess += self._ledger_alpha * (ex - self._excess)

        if self._resp_flights > 0:
            self._resp_flights -= 1
            if self._resp_flights == 0:
                self._resp_label = ""
                self._r_mult[:] = 1.0

        # fleet-heterogeneity floor: unit-to-unit sensitivity-scale spread
        # maps degradation magnitude into irreducible delta uncertainty
        het = (self.cal.scale_scatter * self.delta) ** 2
        sys_var = self._excess + het
        h = self.hist
        h.flight.append(flight)
        h.step_end.append(step_end)
        h.delta.append(self.delta)
        h.delta_std.append(float(np.sqrt(max(self.P, 0) + sys_var)))
        h.delta_std_filter.append(float(np.sqrt(max(self.P, 0))))
        h.proj.append(proj if commissioned else 0.0)
        h.mode.append(self._resp_label)
        return alarm

    # -------------------------------------------------------------------- run

    def run(self, ud, sensor_idx, inject=None):
        """Causal replay. inject: (sensor_pos, bias, k0, k1) on measurements."""
        phi_all = features(ud.w)
        base_all = phi_all @ self.cal.g_coef
        Z = ud.x_s[:, sensor_idx].copy()
        if inject is not None:
            j, bias, k0, k1 = inject
            Z[k0:k1, j] += bias

        flights = ud.cycle
        cur = flights[0]
        acc_nu, acc_phi, acc_resid = [], [], []
        self._flight_clean = True
        for k in range(len(Z)):
            if flights[k] != cur:
                if acc_nu:                       # guard: fully-quarantined flight
                    self._flight_update(int(cur), k - 1,
                                        np.mean(acc_nu, axis=0),
                                        np.mean(acc_phi, axis=0),
                                        np.mean(acc_resid, axis=0))
                acc_nu, acc_phi, acc_resid = [], [], []
                cur = flights[k]
                self._flight_clean = True
            if self.use_channel:
                d_hat = np.clip(phi_all[k] @ self.D,
                                -4.0 * self.cal.sigma, 4.0 * self.cal.sigma)
            else:
                d_hat = 0.0
            pred = base_all[k] + self.cal.health_term(self.delta) + d_hat
            nu = Z[k] - pred
            quarantined = self._diag is not None and self.use_quarantine
            if self._diag is not None or \
                    max(self.sp.max(), self.sm.max()) > 0.25 * self.h_step:
                # anything suspicious this flight: channel must not learn it
                self._flight_clean = False
            self._step_scan(k, int(cur), nu)
            if not quarantined:
                acc_nu.append(nu)
                acc_phi.append(phi_all[k])
                # channel target: model error only (health excluded)
                acc_resid.append(Z[k] - base_all[k]
                                 - self.cal.health_term(self.delta))
        if acc_nu:
            self._flight_update(int(cur), len(Z) - 1,
                                np.mean(acc_nu, axis=0),
                                np.mean(acc_phi, axis=0),
                                np.mean(acc_resid, axis=0))
        return self.hist.asarrays(), self.alarms


def flight_level_sigma(ud, cal, n_flights=10):
    """Commissioning flight-to-flight scatter of per-flight mean residuals."""
    phi = features(ud.w)
    from ..physics.turbofan import SENSOR_IDX
    resid = ud.x_s[:, SENSOR_IDX] - phi @ cal.g_coef
    means = []
    for c in range(1, n_flights + 1):
        m = ud.cycle == c
        if m.any():
            means.append(resid[m].mean(axis=0))
    means = np.array(means)
    sd = means.std(axis=0, ddof=1)
    return np.maximum(sd, 1e-6)


class ClassicalGasPathKF:
    """External baseline: classical recursive gas-path health tracking.

    Represents the established approach (Urban's gas-path analysis lineage;
    Kalman-filter health estimation as in the NASA Glenn line of work):
    a per-sample recursive filter over the health parameter with a
    linearized measurement model, no flight aggregation, no drift
    attribution, no adaptation gating, and filter-posterior-only
    uncertainty. For fairness it receives the SAME commissioning map,
    fleet-calibrated sensitivities, and commissioning window as LiveTwin;
    the comparison isolates the synchronization methodology, not the model.
    """

    def __init__(self, cal, q_step=1e-5, n_commission_flights=10):
        self.cal = cal
        self.M = len(cal.s)
        self.R = cal.sigma**2
        self.q = q_step**2
        self.n_comm = n_commission_flights
        self.delta = 0.0
        self.P = 1e-8
        self.hist = TrackHistory()

    def run(self, ud, sensor_idx, inject=None):
        phi_all = features(ud.w)
        base_all = phi_all @ self.cal.g_coef
        Z = ud.x_s[:, sensor_idx].copy()
        if inject is not None:
            j, bias, k0, k1 = inject
            Z[k0:k1, j] += bias

        flights = ud.cycle
        cur = flights[0]
        for k in range(len(Z)):
            if flights[k] != cur:
                h = self.hist
                h.flight.append(int(cur))
                h.step_end.append(k - 1)
                h.delta.append(self.delta)
                h.delta_std.append(float(np.sqrt(max(self.P, 0))))
                h.delta_std_filter.append(float(np.sqrt(max(self.P, 0))))
                h.proj.append(0.0)
                h.mode.append("")
                cur = flights[k]
            if flights[k] <= self.n_comm:
                continue
            self.P += self.q
            s_loc = self.cal.s_eff(self.delta)
            delta_0 = self.delta
            pred0 = base_all[k] + self.cal.health_term(delta_0)
            for i in range(self.M):
                si = s_loc[i]
                S = si * si * self.P + self.R[i]
                K = self.P * si / S
                innov = (Z[k, i] - pred0[i]) - si * (self.delta - delta_0)
                self.delta += K * innov
                self.P *= (1.0 - K * si)
        h = self.hist
        h.flight.append(int(cur))
        h.step_end.append(len(Z) - 1)
        h.delta.append(self.delta)
        h.delta_std.append(float(np.sqrt(max(self.P, 0))))
        h.delta_std_filter.append(float(np.sqrt(max(self.P, 0))))
        h.proj.append(0.0)
        h.mode.append("")
        return self.hist.asarrays(), []
