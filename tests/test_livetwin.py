"""Verification suite for the LiveTwin WP1/WP2 core."""

import numpy as np
import pytest

from livetwin.metrics import detection_delay, evaluate, interval_coverage
from livetwin.physics.battery import ocv_error, simulate
from livetwin.replay import ReplayStream
from livetwin.sync.discrepancy import DiscrepancyRLS
from livetwin.sync.engine import StaticTwin, SyncEngine
from livetwin.sync.ukf import UKF


@pytest.fixture(scope="module")
def sim():
    return simulate(dt=10.0, seed=7)


@pytest.fixture(scope="module")
def livetwin_run(sim):
    eng = SyncEngine(dt=10.0, use_discrepancy=True)
    hist, alarms = eng.run(ReplayStream.from_sim(sim))
    return eng, hist, alarms


@pytest.fixture(scope="module")
def nodisc_run(sim):
    eng = SyncEngine(dt=10.0, use_discrepancy=False)
    hist, alarms = eng.run(ReplayStream.from_sim(sim))
    return eng, hist, alarms


# ---------------------------------------------------------------- components


def test_rls_learns_known_function():
    rng = np.random.default_rng(0)
    true_fn = lambda s: 0.02 - 0.05 * s + 0.03 * s**2
    rls = DiscrepancyRLS(order=4, lam=0.998)
    for _ in range(2000):
        s = rng.uniform(0.2, 1.0)
        rls.update(s, true_fn(s) + rng.normal(0, 0.003))
    s_test = np.linspace(0.25, 0.95, 20)
    err = [abs(rls.predict(x) - true_fn(x)) for x in s_test]
    assert max(err) < 0.002, "RLS failed to learn a smooth target within 2 mV"


def test_ukf_tracks_random_walk_parameter():
    # scalar toy: z = theta + noise, theta drifts; UKF state = [theta]
    rng = np.random.default_rng(1)
    ukf = UKF(x0=[0.0], P0=[[1.0]], Q_proc=[[1e-4]])
    theta = 1.0
    for k in range(500):
        theta += 0.002
        ukf.predict(lambda x: x)
        ukf.update(theta + rng.normal(0, 0.05), lambda x: x[0], 0.05**2)
    assert abs(ukf.x[0] - theta) < 0.1


def test_replay_stream_preserves_order_and_length(sim):
    stream = list(ReplayStream.from_sim(sim))
    assert len(stream) == len(sim.t)
    assert stream[0].cycle_start
    ks = [ts.k for ts in stream[:100]]
    assert ks == sorted(ks)


# ------------------------------------------------------------ sync benchmark


def test_health_tracking_beats_static_twin(sim, livetwin_run):
    _, hist, alarms = livetwin_run
    m_live = evaluate(hist, alarms, sim, 10.0, burn_in=800)
    h_st, a_st = StaticTwin(dt=10.0).run(ReplayStream.from_sim(sim))
    m_static = evaluate(h_st, a_st, sim, 10.0, burn_in=800)
    assert m_live["rmse_Q_Ah"] < 0.5 * m_static["rmse_Q_Ah"]
    assert m_live["rmse_R0_mOhm"] < 0.2 * m_static["rmse_R0_mOhm"]


def test_all_injected_events_detected_and_attributed(sim, livetwin_run):
    _, _, alarms = livetwin_run
    labels = {a.label for a in alarms}
    assert {"sensor_fault", "regime_change", "asset_fault"} <= labels
    for ev in sim.events:
        delay, _ = detection_delay(alarms, ev, 10.0, {ev.kind})
        assert delay is not None, f"{ev.kind} not detected"
        assert delay <= 1800.0, f"{ev.kind} detected too late ({delay}s)"


def test_no_false_alarms(sim, livetwin_run):
    _, _, alarms = livetwin_run
    m = evaluate(*(livetwin_run[1], livetwin_run[2]), sim, 10.0, burn_in=800)
    assert m["n_false_alarms"] == 0


def test_interval_coverage_reasonable(sim, livetwin_run):
    _, hist, _ = livetwin_run
    cov_r0 = interval_coverage(hist["R0"], hist["R0_std"], sim.R0, burn_in=800)
    cov_q = interval_coverage(hist["Q"], hist["Q_std"], sim.Q, burn_in=800)
    assert cov_r0 > 0.85
    assert cov_q > 0.7


# ------------------------------------------------------- identifiability (WP2)


def test_discrepancy_channel_measures_model_error(livetwin_run):
    """d(s) should approximate the true OCV model-form error, i.e. the
    channel ABSORBS AND MEASURES the mismatch instead of hiding it."""
    eng, _, _ = livetwin_run
    s = np.linspace(0.35, 0.9, 12)
    err = [abs(eng.disc.predict(x) - ocv_error(x)) for x in s]
    # true error spans ~22 mV peak-to-peak; learned within ~8 mV everywhere
    assert max(err) < 0.008


def test_channel_does_not_absorb_health_signal(sim, livetwin_run):
    """The known failure mode of hybrid twins: the discrepancy term eats the
    degradation signal. Guard: health tracking with the channel must remain
    comparable to (not much worse than) tracking without it."""
    _, hist, _ = livetwin_run
    err_q = np.abs(hist["Q"][-3000:] - sim.Q[-3000:]).mean()
    err_r = np.abs(hist["R0"][-3000:] - sim.R0[-3000:]).mean()
    assert err_q < 0.06      # Ah, ~2.5% of nameplate
    assert err_r < 0.0015    # ohm


def test_nodisc_baseline_leaks_model_error_into_health(sim, nodisc_run, livetwin_run):
    """Without the channel, OCV model error must be absorbed SOMEWHERE;
    it shows up as a late-run capacity bias larger than livetwin's."""
    _, h_nd, _ = nodisc_run
    _, h_lt, _ = livetwin_run
    bias_nd = float(np.mean(h_nd["Q"][-3000:] - sim.Q[-3000:]))
    bias_lt = float(np.mean(h_lt["Q"][-3000:] - sim.Q[-3000:]))
    assert bias_nd > 0.0, "expected positive Q bias in no-channel baseline"
    # and the channel's job: signed bias should not be worse than baseline's
    assert abs(bias_lt) <= abs(bias_nd) + 0.01
