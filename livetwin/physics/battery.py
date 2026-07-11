"""Battery testbed: Thevenin equivalent-circuit model + degradation ground truth.

Two OCV curves are defined deliberately:
  - ``ocv_true``  : the "real asset" (includes a low-SOC exponential knee)
  - ``ocv_twin``  : the twin's imperfect physics core (low-order polynomial
                    fit of the true curve) -> structured model-form
                    discrepancy of O(10 mV), a function of SOC only.

This mismatch is what the sync engine's discrepancy channel must absorb
*without* corrupting the health-parameter estimates (identifiability test).
"""

from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- OCV


def ocv_true(soc):
    """Ground-truth open-circuit voltage [V] vs SOC (0..1)."""
    s = np.clip(soc, 0.0, 1.05)
    return (
        3.20
        + 1.10 * s
        - 0.60 * s**2
        + 0.45 * s**3
        - 0.18 * np.exp(-18.0 * s)   # low-SOC knee the twin doesn't know about
    )


# Twin OCV: order-2 polynomial fit of the true curve over the operating range.
_S_FIT = np.linspace(0.15, 1.0, 200)
_TWIN_COEF = np.polyfit(_S_FIT, ocv_true(_S_FIT), 2)


def ocv_twin(soc):
    """Twin's (imperfect) OCV model [V]."""
    return np.polyval(_TWIN_COEF, np.clip(soc, 0.0, 1.05))


def ocv_error(soc):
    """True model-form discrepancy d*(s) = OCV_true - OCV_twin [V]."""
    return ocv_true(soc) - ocv_twin(soc)


# ------------------------------------------------------------------------ parameters


@dataclass
class BatteryParams:
    Q: float = 2.5        # capacity [Ah]
    R0: float = 0.050     # ohmic resistance [ohm]
    R1: float = 0.030     # polarization resistance [ohm]
    C1: float = 1500.0    # polarization capacitance [F]


# -------------------------------------------------------------------------- dynamics


def step_dynamics(soc, vrc, current, Q, R0, R1, C1, dt, ocv_fn):
    """One discrete step of the equivalent-circuit model.

    Returns (soc_next, vrc_next, v_terminal_now).
    Sign convention: current > 0 is discharge.
    """
    v_term = ocv_fn(soc) - vrc - current * R0
    a = np.exp(-dt / (R1 * C1))
    vrc_next = vrc * a + R1 * (1.0 - a) * current
    soc_next = np.clip(soc - current * dt / (3600.0 * Q), 0.0, 1.05)
    return soc_next, vrc_next, v_term


# ------------------------------------------------------------------- ground-truth sim


@dataclass
class Event:
    kind: str          # 'sensor_fault' | 'asset_fault' | 'regime_change'
    step_start: int
    step_end: int      # inclusive-exclusive; for point events == start + duration
    detail: str = ""


@dataclass
class SimResult:
    t: np.ndarray            # [N] time [s]
    current: np.ndarray      # [N] input current [A]
    v_meas: np.ndarray       # [N] measured terminal voltage [V]
    cycle_start: np.ndarray  # [N] bool, True on first step of each cycle
    # hidden truth
    soc: np.ndarray
    Q: np.ndarray
    R0: np.ndarray
    v_clean: np.ndarray
    events: list = field(default_factory=list)


def simulate(
    n_cycles=60,
    dt=10.0,
    seed=7,
    sensor_fault_cycle=22,
    sensor_bias=0.020,          # +20 mV bias window
    sensor_fault_len=150,       # steps
    regime_change_cycle=35,
    regime_amp=1.6,
    asset_fault_cycle=45,
    r0_jump=0.018,              # abrupt resistance jump [ohm]
    fade_total=0.10,            # 10% capacity fade over the run (accelerated aging)
    r0_growth=0.30,             # +30% gradual R0 growth over the run
    noise_std=0.003,            # 3 mV voltage sensor noise
):
    """Generate an accelerated run-to-degradation dataset with injected events."""
    rng = np.random.default_rng(seed)
    p = BatteryParams()

    rows_t, rows_i, rows_v, rows_vc = [], [], [], []
    rows_soc, rows_q, rows_r0, rows_cs = [], [], [], []
    events = []
    t = 0.0
    step = 0
    r0_jumped = 0.0

    for c in range(n_cycles):
        frac = c / max(n_cycles - 1, 1)
        Q_c = p.Q * (1.0 - fade_total * frac**0.8)
        if c == asset_fault_cycle:
            r0_jumped = r0_jump
            events.append(Event("asset_fault", step, step + 1,
                                f"R0 jump +{r0_jump*1e3:.0f} mOhm at cycle {c}"))
        R0_c = p.R0 * (1.0 + r0_growth * frac) + r0_jumped

        amp = regime_amp if c >= regime_change_cycle else 1.0
        if c == regime_change_cycle:
            events.append(Event("regime_change", step, step + 1,
                                f"duty-cycle amplitude x{regime_amp} from cycle {c}"))

        i_hi = 2.2 * amp * (1.0 + 0.05 * np.sin(1.7 * c))
        i_lo = 1.0 * amp

        sensor_window = None
        if c == sensor_fault_cycle:
            start_in = 60
            sensor_window = (step + start_in, step + start_in + sensor_fault_len)
            events.append(Event("sensor_fault", sensor_window[0], sensor_window[1],
                                f"+{sensor_bias*1e3:.0f} mV bias for "
                                f"{sensor_fault_len} steps in cycle {c}"))

        soc, vrc = 0.98, 0.0
        k = 0
        while soc > 0.25 and k < 400:
            ph = k % 60
            cur = i_hi if ph < 40 else (i_lo if ph < 50 else 0.05)
            soc_n, vrc_n, v = step_dynamics(
                soc, vrc, cur, Q_c, R0_c, p.R1, p.C1, dt, ocv_true
            )
            vm = v + rng.normal(0.0, noise_std)
            if sensor_window and sensor_window[0] <= step < sensor_window[1]:
                vm += sensor_bias

            rows_t.append(t); rows_i.append(cur); rows_v.append(vm)
            rows_vc.append(v); rows_soc.append(soc)
            rows_q.append(Q_c); rows_r0.append(R0_c)
            rows_cs.append(k == 0)

            soc, vrc = soc_n, vrc_n
            t += dt
            step += 1
            k += 1

    return SimResult(
        t=np.array(rows_t),
        current=np.array(rows_i),
        v_meas=np.array(rows_v),
        cycle_start=np.array(rows_cs, dtype=bool),
        soc=np.array(rows_soc),
        Q=np.array(rows_q),
        R0=np.array(rows_r0),
        v_clean=np.array(rows_vc),
        events=events,
    )
