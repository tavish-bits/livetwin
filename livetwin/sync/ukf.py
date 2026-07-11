"""Augmented-state Unscented Kalman Filter (additive noise form).

State vector = [fast physical states | slow health parameters]; health
parameters are modelled as random walks with small process noise, which is
what makes this a *joint state-parameter* estimator (RQ1).
"""

import numpy as np


class UKF:
    def __init__(self, x0, P0, Q_proc, alpha=0.3, beta=2.0, kappa=0.0):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.Q_proc = np.asarray(Q_proc, dtype=float).copy()
        self.n = len(self.x)

        lam = alpha**2 * (self.n + kappa) - self.n
        self._lam = lam
        self.Wm = np.full(2 * self.n + 1, 1.0 / (2.0 * (self.n + lam)))
        self.Wc = self.Wm.copy()
        self.Wm[0] = lam / (self.n + lam)
        self.Wc[0] = self.Wm[0] + (1.0 - alpha**2 + beta)

        # exposed after each update
        self.innovation = 0.0
        self.S = 1.0

    # ------------------------------------------------------------- sigma points

    def _sigma_points(self):
        n = self.n
        P = 0.5 * (self.P + self.P.T)
        jitter = 1e-12
        for _ in range(6):
            try:
                L = np.linalg.cholesky((n + self._lam) * (P + jitter * np.eye(n)))
                break
            except np.linalg.LinAlgError:
                jitter *= 100.0
        else:  # pragma: no cover
            L = np.linalg.cholesky((n + self._lam) * np.diag(np.diag(P) + 1e-6))
        pts = np.empty((2 * n + 1, n))
        pts[0] = self.x
        for i in range(n):
            pts[1 + i] = self.x + L[:, i]
            pts[1 + n + i] = self.x - L[:, i]
        return pts

    # ---------------------------------------------------------------- predict

    def predict(self, f, clip=None):
        pts = self._sigma_points()
        prop = np.array([f(p) for p in pts])
        if clip is not None:
            prop = np.clip(prop, clip[0], clip[1])
        self.x = self.Wm @ prop
        d = prop - self.x
        self.P = (self.Wc[:, None] * d).T @ d + self.Q_proc
        self._prop = prop  # reuse in update

    # ----------------------------------------------------------------- update

    def update(self, z, h, R):
        """Scalar-measurement update. h maps state -> predicted measurement."""
        pts = self._sigma_points()
        zs = np.array([h(p) for p in pts])
        z_hat = self.Wm @ zs
        dz = zs - z_hat
        S = float(self.Wc @ dz**2 + R)
        dx = pts - self.x
        Pxz = (self.Wc * dz) @ dx
        K = Pxz / S
        nu = float(z - z_hat)
        self.x = self.x + K * nu
        self.P = self.P - np.outer(K, K) * S
        self.P = 0.5 * (self.P + self.P.T)
        self.innovation, self.S = nu, S
        return nu, S
