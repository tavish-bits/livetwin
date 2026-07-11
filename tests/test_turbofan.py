"""Verification for the N-CMAPSS turbofan testbed (WP1 flagship)."""

from pathlib import Path

import numpy as np
import pytest

H5 = "/sessions/intelligent-trusting-curie/mnt/EP2/data/N-CMAPSS_DS01-005.h5"
CACHE = "/tmp/ep2/cache"

pytestmark = pytest.mark.skipif(not Path(H5).exists(),
                                reason="N-CMAPSS data not present")

from livetwin.data.ncmapss import extract_unit, FlightReplay
from livetwin.physics.turbofan import SENSOR_IDX, SENSORS, calibrate
from livetwin.sync.turbofan_tracker import TurbofanTracker, flight_level_sigma


@pytest.fixture(scope="module")
def units():
    return {u: extract_unit(H5, u, stride=10, cache_dir=CACHE)
            for u in range(1, 7)}


@pytest.fixture(scope="module")
def u1_run(units):
    ud = units[1]
    cal = calibrate(ud, [units[v] for v in range(2, 7)])
    fs = flight_level_sigma(ud, cal)
    tr = TurbofanTracker(cal, fs, use_channel=False)
    hist, alarms = tr.run(ud, SENSOR_IDX)
    return ud, cal, hist, alarms


def test_loader_schema(units):
    ud = units[1]
    assert ud.w.shape[1] == 4 and ud.x_s.shape[1] == 14
    assert ud.theta.shape[1] == 10
    assert ud.events and ud.events[0]["kind"] == "degradation_onset"
    n = sum(1 for _ in FlightReplay(ud))
    assert n == len(ud.t)


def test_sensitivity_signs_physical(u1_run):
    """HPT efficiency loss (delta<0) must raise T48/T50/Wf, lower Nc."""
    _, cal, _, _ = u1_run
    s = dict(zip(SENSORS, cal.s))
    assert s["T48"] < 0 and s["T50"] < 0   # temps rise as delta drops
    assert s["Wf"] < 0                     # fuel flow rises
    assert s["Nc"] > 0                     # core speed drops


def test_hidden_health_tracking(u1_run):
    ud, _, hist, _ = u1_run
    d0 = ud.theta[ud.cycle <= 10, 6].mean()
    truth = ud.theta[hist["step_end"].astype(int), 6] - d0
    comm = hist["flight"] > 10
    err = hist["delta"][comm] - truth[comm]
    assert np.sqrt((err**2).mean()) < 5e-4       # < 0.05% efficiency
    assert abs(err[-20:].mean()) < 1e-3


def test_interval_coverage(u1_run):
    ud, _, hist, _ = u1_run
    d0 = ud.theta[ud.cycle <= 10, 6].mean()
    truth = ud.theta[hist["step_end"].astype(int), 6] - d0
    comm = hist["flight"] > 10
    err = hist["delta"][comm] - truth[comm]
    cov = np.mean(np.abs(err) <= 1.645 * hist["delta_std"][comm])
    assert cov > 0.8


def test_injected_sensor_fault_detected_and_attributed(units):
    ud = units[1]
    cal = calibrate(ud, [units[v] for v in range(2, 7)])
    fs = flight_level_sigma(ud, cal)
    j = SENSORS.index("T48")
    k0 = int(ud.events[0]["step"] * 0.55)
    tr = TurbofanTracker(cal, fs, use_channel=False)
    hist, alarms = tr.run(ud, SENSOR_IDX,
                          inject=(j, 4.0 * cal.sigma[j], k0, k0 + 2000))
    hits = [a for a in alarms if a.label == "sensor_fault"
            and k0 <= a.step <= k0 + 6000]
    assert hits, "injected T48 bias not detected"
    assert "T48" in hits[0].detail
    # health estimate not corrupted during the fault
    d0 = ud.theta[ud.cycle <= 10, 6].mean()
    truth = ud.theta[hist["step_end"].astype(int), 6] - d0
    fmask = (hist["step_end"] >= k0) & (hist["step_end"] <= k0 + 4000)
    assert np.abs(hist["delta"][fmask] - truth[fmask]).max() < 1e-3


def test_projection_guarantee(units):
    """Channel output must be structurally orthogonal to the health
    subspace in the estimator metric, even under continuous adaptation,
    and health tracking must remain clean."""
    ud = units[1]
    cal = calibrate(ud, [units[v] for v in range(2, 7)])
    fs = flight_level_sigma(ud, cal)
    tr = TurbofanTracker(cal, fs, use_channel=True, use_projection=True,
                         continuous_channel=True)
    hist, _ = tr.run(ud, SENSOR_IDX)
    # numerical guarantee: no leakage along the health inversion direction
    leak = np.abs(tr.D @ (cal.s / fs**2)).max()
    assert leak < 1e-8
    # health tracking unharmed by continuous channel adaptation
    d0 = ud.theta[ud.cycle <= 10, 6].mean()
    truth = ud.theta[hist["step_end"].astype(int), 6] - d0
    comm = hist["flight"] > 10
    err = hist["delta"][comm] - truth[comm]
    assert np.sqrt((err**2).mean()) < 5e-4
    assert abs(err[-20:].mean()) < 1e-3
