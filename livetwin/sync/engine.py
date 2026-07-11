"""SyncEngine: composes UKF + discrepancy channel + drift monitor.

State: x = [SOC, V_RC, Q (Ah), R0 (ohm)]  — health params as slow states.
Measurement model: V = OCV_twin(SOC) + d_hat(SOC) - V_RC - I*R0
where d_hat is the online-learned discrepancy channel (frozen w.r.t. the
UKF update, i.e. treated as a known correction).

Attribution-gated responses:
  asset_fault      -> boost health-state process noise (fast re-sync)
  sensor_fault     -> inflate measurement noise + freeze discrepancy updates
  regime_change    -> no-op (input is known); reset detector
  model_inadequacy -> temporarily faster discrepancy forgetting

Identifiability-preserving separation (the WP2 anti-drift mechanism):
  1. COMMISSIONING (first `warmup` steps): health states near-frozen at their
     nameplate values while the discrepancy channel learns fast. Model-form
     error is quasi-static; degradation over a few cycles is negligible, so
     the channel captures d(s) at known health.
  2. OPERATION: the channel is FROZEN by default; it reopens only when
     drift attribution says MODEL_INADEQUACY, and then only at REST steps
     (|I| ~ 0), where the R0*I signature vanishes so resistance drift
     cannot leak into d(s). Adaptation is attribution-gated, not
     continuous -- that is the identifiability mechanism.
"""

from dataclasses import dataclass, field

import numpy as np

from ..physics.battery import BatteryParams, ocv_twin
from .attribution import DriftMonitor
from .discrepancy import DiscrepancyRLS
from .ukf import UKF


@dataclass
class History:
    t: list = field(default_factory=list)
    soc: list = field(default_factory=list)
    Q: list = field(default_factory=list)
    Q_std: list = field(default_factory=list)
    R0: list = field(default_factory=list)
    R0_std: list = field(default_factory=list)
    nu: list = field(default_factory=list)
    S: list = field(default_factory=list)
    cusum: list = field(default_factory=list)
    disc_mag: list = field(default_factory=list)
    mode: list = field(default_factory=list)   # active response label or ''
    # UQ ledger decomposition
    Q_std_filter: list = field(default_factory=list)
    R0_std_filter: list = field(default_factory=list)
    sigma_d: list = field(default_factory=list)

    def asarrays(self):
        return {k: np.array(v) for k, v in self.__dict__.items()}


class SyncEngine:
    RESPONSE_STEPS = 300
    HEALTH_BOOST = 150.0     # process-noise multiplier on [Q, R0] after asset alarm
    SENSOR_R_INFLATE = 25.0
    REST_CURRENT = 0.2       # |I| below this counts as a rest step [A]

    def __init__(self, dt=10.0, use_discrepancy=True, warmup=300,
                 x0=(0.98, 0.0, 2.5, 0.050), params=None):
        self.dt = dt
        self.p = params or BatteryParams()
        self.use_discrepancy = use_discrepancy
        self.warmup = warmup

        P0 = np.diag([0.02**2, 0.01**2, 0.08**2, 0.008**2])
        self.q_nominal = np.diag([5e-5**2, 1e-4**2, 1.2e-3**2, 1.5e-5**2])
        self.q_commissioning = self.q_nominal.copy()
        self.q_commissioning[2, 2] = 1e-16   # health frozen while d(s) is learned
        self.q_commissioning[3, 3] = 1e-16
        self.ukf = UKF(np.array(x0), P0,
                       self.q_commissioning.copy() if use_discrepancy
                       else self.q_nominal.copy())

        self.R_nominal = 0.004**2
        self.disc = DiscrepancyRLS(lam=0.998)   # fast during commissioning
        self.lam_operational = 0.99995          # 10x slower afterwards
        self.monitor = DriftMonitor(warmup=warmup)
        self.hist = History()

        self._response = None       # (label, steps_remaining)
        self._quarantined = False   # health frozen while diagnosis runs
        self._commissioned = not use_discrepancy or warmup == 0
        # open-loop replica (pure coulomb counting at nameplate health) used
        # as the regression target source during commissioning: no filter
        # feedback -> the channel sees the raw model-form error.
        self._ol_soc, self._ol_vrc = x0[0], x0[1]
        self._Q0, self._R00 = x0[2], x0[3]

        # ---- UQ ledger state ----
        # Running estimate of *systematic* residual model error, measured as
        # innovation excess over the filter's own S at rest steps (clean of
        # R0*I). This is the model-form uncertainty the filter posterior
        # cannot see; it is added to reported health uncertainty via the
        # testbed sensitivities below (V-per-Ah and V-per-ohm).
        self._rest_excess = 0.0      # EMA of max(nu^2 - S, 0) at rest steps
        self._ledger_alpha = 0.02
        self.G_Q = 0.06              # |dV/dQ| within-cycle sensitivity [V/Ah]
        self.G_R0 = 2.0              # |dV/dR0| ~ RMS current [V/ohm]

    # ------------------------------------------------------------------ models

    def _f(self, u):
        p = self.p

        def f(x):
            soc, vrc, Q, R0 = x
            Q = max(Q, 0.3)
            a = np.exp(-self.dt / (p.R1 * p.C1))
            return np.array([
                np.clip(soc - u * self.dt / (3600.0 * Q), 0.0, 1.05),
                vrc * a + p.R1 * (1.0 - a) * u,
                Q,
                R0,
            ])
        return f

    def _h(self, u):
        d = self.disc.predict if self.use_discrepancy else (lambda s: 0.0)

        def h(x):
            soc, vrc, Q, R0 = x
            return ocv_twin(soc) + d(soc) - vrc - u * max(R0, 1e-4)
        return h

    # ----------------------------------------------------------------- responses

    def _apply_response(self, label):
        self._response = (label, self.RESPONSE_STEPS)
        if label == "asset_fault":
            self.ukf.Q_proc = self.q_nominal.copy()
            self.ukf.Q_proc[2, 2] *= self.HEALTH_BOOST
            self.ukf.Q_proc[3, 3] *= self.HEALTH_BOOST
        elif label == "sensor_fault":
            self.disc.frozen = True
        elif label == "model_inadequacy":
            self.disc.lam = 0.9995   # mild speedup only: aggressive forgetting
                                     # lets the channel steal health signal

    def _decay_response(self):
        if self._response is None:
            return
        label, n = self._response
        n -= 1
        if n <= 0:
            self.ukf.Q_proc = self.q_nominal.copy()
            self.disc.frozen = False
            self.disc.lam = self.disc.lam_nominal
            self._response = None
        else:
            self._response = (label, n)

    @property
    def active_mode(self):
        return self._response[0] if self._response else ""

    # ---------------------------------------------------------------------- step

    def step(self, ts):
        """Consume one TimeStep from the replay stream."""
        if not self._commissioned and ts.k >= self.warmup:
            # end of commissioning: unfreeze health, slow the channel down
            self.ukf.Q_proc = self.q_nominal.copy()
            self.disc.lam = self.disc.lam_nominal = self.lam_operational
            # honest restart uncertainty on health after the frozen phase
            self.ukf.P[2, 2] = max(self.ukf.P[2, 2], 0.03**2)
            self.ukf.P[3, 3] = max(self.ukf.P[3, 3], 0.003**2)
            self._commissioned = True

        if ts.cycle_start:
            # asset back at known reference condition (full charge)
            self.ukf.x[0], self.ukf.x[1] = 0.98, 0.0
            self.ukf.P[0, :] = self.ukf.P[:, 0] = 0.0
            self.ukf.P[1, :] = self.ukf.P[:, 1] = 0.0
            self.ukf.P[0, 0] = 0.005**2
            self.ukf.P[1, 1] = 0.005**2

        # NOTE order: measurement z_k corresponds to the CURRENT state x_k;
        # update first, then propagate to k+1 with u_k. (Propagating first
        # misaligns z_k with x_{k+1} and biases the discrepancy channel.)
        soc_prior = float(self.ukf.x[0])

        # QUARANTINE while attribution diagnoses: dead-reckon (measurement
        # updates suppressed via huge R) and freeze health/channel. Otherwise
        # adaptive absorption reshapes the very innovations the classifier
        # needs -- a sensor bias half-absorbed into R0/Q looks like an asset
        # fault -- and corrupts health estimates before the fault is even
        # labelled. Restored (response-aware) when diagnosis ends.
        diagnosing = self.monitor.diagnosing
        if diagnosing and not self._quarantined:
            qp = self.ukf.Q_proc.copy()
            qp[2, 2] = qp[3, 3] = 1e-16
            self.ukf.Q_proc = qp
            self.disc.frozen = True
            self._quarantined = True
        elif not diagnosing and self._quarantined:
            self.ukf.Q_proc = self.q_nominal.copy()
            if self.active_mode == "asset_fault":
                self.ukf.Q_proc[2, 2] *= self.HEALTH_BOOST
                self.ukf.Q_proc[3, 3] *= self.HEALTH_BOOST
            if self.active_mode != "sensor_fault":
                self.disc.frozen = False
            self._quarantined = False

        R = self.R_nominal
        if diagnosing:
            R *= 1e6          # dead-reckoning: innovation stays raw
        elif self.active_mode == "sensor_fault":
            R *= self.SENSOR_R_INFLATE
        nu, S = self.ukf.update(ts.z, self._h(ts.u), R)

        # discrepancy channel updates.
        # COMMISSIONING: supervised fit on OPEN-LOOP physics residuals
        # (coulomb counting at nameplate health, no filter feedback), so the
        # filter cannot hide part of the model error in its state estimate.
        # OPERATION: frozen unless attribution says MODEL_INADEQUACY, and
        # then only at rest steps (R0*I signature vanishes there).
        if self.use_discrepancy:
            if not self._commissioned:
                if ts.cycle_start:
                    self._ol_soc, self._ol_vrc = 0.98, 0.0
                v_ol = (ocv_twin(self._ol_soc) - self._ol_vrc
                        - ts.u * self._R00)
                self.disc.update(self._ol_soc, ts.z - v_ol)
                # advance the open-loop replica with the known input
                p = self.p
                a_rc = np.exp(-self.dt / (p.R1 * p.C1))
                self._ol_vrc = self._ol_vrc * a_rc + p.R1 * (1 - a_rc) * ts.u
                self._ol_soc = float(np.clip(
                    self._ol_soc - ts.u * self.dt / (3600.0 * self._Q0),
                    0.0, 1.05))
            else:
                at_rest = abs(ts.u) < self.REST_CURRENT
                adapt_open = self.active_mode == "model_inadequacy"
                if at_rest and adapt_open:
                    d_prior = self.disc.predict(soc_prior)
                    self.disc.update(soc_prior, nu + d_prior)

        # ledger update: systematic residual error observed at rest steps
        if self._commissioned and abs(ts.u) < self.REST_CURRENT \
                and self.active_mode != "sensor_fault":
            excess = max(nu * nu - S, 0.0)
            self._rest_excess += self._ledger_alpha * (excess - self._rest_excess)

        alarm = self.monitor.step(ts.k, nu, S, ts.u, soc_prior)
        if alarm is not None and self._response is None:
            self._apply_response(alarm.label)
        self._decay_response()

        # propagate to the next step with the known input
        self.ukf.predict(self._f(ts.u))

        # reported health uncertainty = filter posterior (+) ledger term
        sigma_d = np.sqrt(self._rest_excess)
        q_std_f = float(np.sqrt(max(self.ukf.P[2, 2], 0)))
        r_std_f = float(np.sqrt(max(self.ukf.P[3, 3], 0)))
        q_std = float(np.sqrt(q_std_f**2 + (sigma_d / self.G_Q) ** 2))
        r_std = float(np.sqrt(r_std_f**2 + (sigma_d / self.G_R0) ** 2))

        h = self.hist
        h.t.append(ts.t)
        h.soc.append(float(self.ukf.x[0]))
        h.Q.append(float(self.ukf.x[2]))
        h.Q_std.append(q_std)
        h.R0.append(float(self.ukf.x[3]))
        h.R0_std.append(r_std)
        h.Q_std_filter.append(q_std_f)
        h.R0_std_filter.append(r_std_f)
        h.sigma_d.append(float(sigma_d))
        h.nu.append(nu)
        h.S.append(S)
        h.cusum.append(max(self.monitor.gp, self.monitor.gm))
        h.disc_mag.append(self.disc.magnitude() if self.use_discrepancy else 0.0)
        h.mode.append(self.active_mode)
        return alarm

    def run(self, stream, progress_every=0):
        alarms = []
        for ts in stream:
            a = self.step(ts)
            if a:
                alarms.append(a)
        return self.hist.asarrays(), alarms


class StaticTwin:
    """Baseline: built-once twin — coulomb counting with initial parameters."""

    def __init__(self, dt=10.0, x0=(0.98, 0.0, 2.5, 0.050), params=None):
        self.dt = dt
        self.p = params or BatteryParams()
        self.x0 = x0

    def run(self, stream):
        soc, vrc = self.x0[0], self.x0[1]
        Q0, R00 = self.x0[2], self.x0[3]
        p = self.p
        hist = History()
        a = np.exp(-self.dt / (p.R1 * p.C1))
        for ts in stream:
            if ts.cycle_start:
                soc, vrc = 0.98, 0.0
            v_pred = ocv_twin(soc) - vrc - ts.u * R00
            nu = ts.z - v_pred
            vrc = vrc * a + p.R1 * (1.0 - a) * ts.u
            soc = np.clip(soc - ts.u * self.dt / (3600.0 * Q0), 0.0, 1.05)
            hist.t.append(ts.t); hist.soc.append(soc)
            hist.Q.append(Q0); hist.Q_std.append(np.nan)
            hist.R0.append(R00); hist.R0_std.append(np.nan)
            hist.nu.append(nu); hist.S.append(np.nan)
            hist.cusum.append(np.nan); hist.disc_mag.append(0.0)
            hist.mode.append("")
            hist.Q_std_filter.append(np.nan)
            hist.R0_std_filter.append(np.nan)
            hist.sigma_d.append(np.nan)
        return hist.asarrays(), []
