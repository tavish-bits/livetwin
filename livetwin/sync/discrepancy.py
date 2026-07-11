"""Online model-discrepancy channel (RLS with forgetting).

Learns the physics residual as a function of SOC ONLY. This basis restriction
is the identifiability-preserving design choice (WP2/WP3): resistance-type
health changes produce residuals proportional to the *current* I, and
capacity-type changes produce residuals growing with *charge throughput
within a cycle* — neither is expressible in a pure-SOC polynomial basis
evaluated across varying duty cycles, so the channel can absorb OCV
model-form error without absorbing health-parameter signal.
"""

import numpy as np


class DiscrepancyRLS:
    def __init__(self, order=4, lam=0.9995, p0=0.5, clip=0.10):
        self.order = order
        self.lam_nominal = lam
        self.lam = lam
        self.theta = np.zeros(order + 1)
        self.P = np.eye(order + 1) * p0
        self.clip = clip
        self.frozen = False

    def _phi(self, soc):
        return np.array([soc**i for i in range(self.order + 1)])

    def predict(self, soc):
        return float(np.clip(self._phi(soc) @ self.theta, -self.clip, self.clip))

    def update(self, soc, target):
        """target = measured voltage minus *physics-only* prediction."""
        if self.frozen:
            return
        phi = self._phi(soc)
        denom = self.lam + phi @ self.P @ phi
        k = (self.P @ phi) / denom
        err = target - phi @ self.theta
        self.theta = self.theta + k * err
        self.P = (self.P - np.outer(k, phi @ self.P)) / self.lam
        # keep P bounded (forgetting can blow it up during low excitation)
        tr = np.trace(self.P)
        if tr > 50.0:
            self.P *= 50.0 / tr

    def magnitude(self):
        """Energy of the learned discrepancy (for the UQ ledger)."""
        s = np.linspace(0.2, 1.0, 50)
        return float(np.sqrt(np.mean([self.predict(x) ** 2 for x in s])))
