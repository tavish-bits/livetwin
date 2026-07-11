"""N-CMAPSS DS01 benchmark: real-flight-data validation of the LiveTwin sync
methodology (6 units, leave-one-unit-out calibration, hidden-truth scoring).

Methods:
  static    -- commissioned twin, never updated (delta == 0)
  noquar    -- tracker without diagnosis quarantine (ablation)
  livetwin  -- full tracker (quarantined diagnosis, attribution-gated responses)

Scenarios:
  natural   -- data as recorded (real degradation onset per hs flag)
  injected  -- +4 sigma bias on T48 for 2000 steps, mid pre-onset window
               (sensor-fault detection/attribution + corruption ablation)

Outputs: results/turbofan_results.json
"""

import json
from pathlib import Path

import numpy as np

from livetwin.data.ncmapss import extract_unit
from livetwin.physics.turbofan import SENSOR_IDX, SENSORS, calibrate
from livetwin.sync.turbofan_tracker import (ClassicalGasPathKF,
    TurbofanTracker, flight_level_sigma)

H5 = "/sessions/intelligent-trusting-curie/mnt/EP2/data/N-CMAPSS_DS01-005.h5"
CACHE = "/tmp/ep2/cache"
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
N_COMM = 10
Z90 = 1.645
T48_POS = SENSORS.index("T48")


def eval_run(ud, hist, alarms, inject=None):
    truth_abs = ud.theta[hist["step_end"].astype(int), 6]
    d0 = ud.theta[ud.cycle <= N_COMM, 6].mean()
    truth = truth_abs - d0                    # relative to commissioning
    comm = hist["flight"] > N_COMM
    err = hist["delta"][comm] - truth[comm]
    onset_c = ud.events[0]["cycle"]

    out = {
        "rmse": float(np.sqrt((err**2).mean())),
        "late_bias": float(err[-20:].mean()),
        "coverage90": float(np.mean(np.abs(err) <= Z90 * hist["delta_std"][comm])),
        "width90": float(2 * Z90 * hist["delta_std"][comm].mean()),
        "end_est": float(hist["delta"][-1]),
        "end_true": float(truth[-1]),
        "onset_cycle": int(onset_c),
    }
    # alarm-based (rate) detection of the natural onset
    det = [a.flight for a in alarms if a.label == "asset_fault"
           and a.flight >= onset_c]
    out["onset_alarm_delay_flights"] = (det[0] - onset_c) if det else None
    # level-based detection: CI excludes commissioning baseline (0), 2 consec
    fl = hist["flight"]
    ub = hist["delta"] + Z90 * hist["delta_std"]
    sig = (ub < 0) & (fl > N_COMM)
    lvl = None
    for i in range(len(sig) - 1):
        if sig[i] and sig[i + 1]:
            lvl = int(fl[i])
            break
    out["degradation_confirmed_flight"] = lvl
    out["onset_level_delay_flights"] = (lvl - onset_c) if lvl else None
    # false alarms: actionable labels before onset (advisory inadequacy excluded)
    pre = [a for a in alarms if a.flight < onset_c]
    out["pre_onset_actionable_fa"] = sum(1 for a in pre
                                         if a.label != "model_inadequacy")
    out["pre_onset_advisory"] = sum(1 for a in pre
                                    if a.label == "model_inadequacy")
    out["n_alarms"] = len(alarms)

    if inject is not None:
        j, bias, k0, k1 = inject
        det_inj = [a for a in alarms if a.label == "sensor_fault"
                   and k0 <= a.step <= k1 + 4000]
        out["inject_detected"] = bool(det_inj)
        out["inject_delay_steps"] = (det_inj[0].step - k0) if det_inj else None
        out["inject_label_detail"] = det_inj[0].detail if det_inj else None
        # corruption: delta deviation during fault vs local truth
        fmask = (hist["step_end"] >= k0) & (hist["step_end"] <= k1 + 2000)
        if fmask.any():
            out["inject_delta_excursion"] = float(
                np.abs(hist["delta"][fmask] - truth[fmask]).max())
    return out


def main(u_start=1, u_end=7):
    units = {u: extract_unit(H5, u, stride=10, cache_dir=CACHE)
             for u in range(1, 7)}
    rows = []
    for u in range(u_start, u_end):
        ud = units[u]
        cal = calibrate(ud, [units[v] for v in range(1, 7) if v != u])
        fs = flight_level_sigma(ud, cal)
        onset_step = ud.events[0]["step"]
        k0 = int(onset_step * 0.55)
        bmax = 4.0 * cal.sigma[T48_POS]
        inj = (T48_POS, bmax, k0, k0 + 2000)

        def ramp(L, hold=2000):
            bias = np.concatenate([np.linspace(0.0, bmax, L),
                                   np.full(hold, bmax)])
            return (T48_POS, bias, k0, k0 + L + hold)

        scenarios = [("natural", None), ("injected", inj),
                     ("ramp2000", ramp(2000)), ("ramp8000", ramp(8000))]
        for scenario, inject in scenarios:
            methods = [
                ("static", None),
                ("classical_ekf", "classical"),
                ("noquar", dict(use_channel=False, use_quarantine=False)),
                ("chan_off", dict(use_channel=False, use_quarantine=True)),
                ("chan_unproj", dict(use_channel=True, use_projection=False,
                                     use_quarantine=True)),
                ("chan_cont", dict(use_channel=True, use_projection=True,
                                   continuous_channel=True,
                                   use_quarantine=True)),
                ("livetwin", dict(use_channel=True, use_projection=True,
                                  use_quarantine=True)),
            ]
            if scenario.startswith("ramp"):
                methods = [m for m in methods
                           if m[0] in ("classical_ekf", "livetwin")]
            for method, kw in methods:
                if method == "static":
                    n_fl = int(ud.cycle.max())
                    d0m = np.zeros(n_fl)
                    steps = np.array([np.where(ud.cycle == c)[0].max()
                                      for c in range(1, n_fl + 1)])
                    hist = {"flight": np.arange(1, n_fl + 1),
                            "step_end": steps,
                            "delta": d0m, "delta_std": np.full(n_fl, np.nan)}
                    alarms = []
                elif kw == "classical":
                    tr = ClassicalGasPathKF(cal)
                    hist, alarms = tr.run(ud, SENSOR_IDX, inject=inject)
                else:
                    tr = TurbofanTracker(cal, fs, **kw)
                    hist, alarms = tr.run(ud, SENSOR_IDX, inject=inject)
                m = eval_run(ud, hist, alarms, inject=inject)
                m.update(unit=u, method=method, scenario=scenario)
                rows.append(m)
                if method != "static" and scenario == "natural":
                    np.savez_compressed(
                        RESULTS / f"turbofan_track_u{u}_{method}.npz",
                        flight=hist["flight"], delta=hist["delta"],
                        delta_std=hist["delta_std"],
                        step_end=hist["step_end"])
        print(f"unit {u} done", flush=True)

    with open(RESULTS / "turbofan_rows.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    all_rows = [json.loads(l) for l in open(RESULTS / "turbofan_rows.jsonl")]
    dedup = {(r["unit"], r["method"], r["scenario"]): r for r in all_rows}
    rows = list(dedup.values())
    with open(RESULTS / "turbofan_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("written", RESULTS / "turbofan_results.json", len(rows), "rows")

    # compact summary
    for method in ["static", "classical_ekf", "noquar", "chan_off",
                   "chan_unproj", "chan_cont", "livetwin"]:
        nat = [r for r in rows if r["method"] == method
               and r["scenario"] == "natural"]
        inj = [r for r in rows if r["method"] == method
               and r["scenario"] == "injected"]
        print(f"[{method}] natural: RMSE {np.mean([r['rmse'] for r in nat]):.5f}"
              f" | cov {np.nanmean([r['coverage90'] for r in nat]):.2f}"
              f" | actFA {sum(r['pre_onset_actionable_fa'] for r in nat)}")
        if method != "static":
            det = [r for r in inj if r.get("inject_detected")]
            exc = [r.get("inject_delta_excursion") for r in inj
                   if r.get("inject_delta_excursion") is not None]
            print(f"           injected: detected {len(det)}/6"
                  f" | excursion max {max(exc) if exc else float('nan'):.5f}")


if __name__ == "__main__":
    import sys
    a = [int(x) for x in sys.argv[1:3]] if len(sys.argv) > 2 else [1, 7]
    main(a[0], a[1])
