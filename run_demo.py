"""End-to-end LiveTwin demo (WP1+WP2 on the battery testbed).

Replay of an accelerated-aging run with three injected events
(sensor bias, duty-cycle regime change, abrupt R0 fault), consumed live by
three twins:

  static    — built-once twin, never updated (the industry status quo)
  ukf_nodisc— joint state-parameter UKF, no discrepancy channel
  livetwin  — UKF + identifiability-preserving discrepancy channel
              + drift attribution with gated responses

Outputs: results/metrics.json + plots.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from livetwin.metrics import evaluate
from livetwin.physics.battery import ocv_error, simulate
from livetwin.replay import ReplayStream
from livetwin.sync.engine import StaticTwin, SyncEngine

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
DT = 10.0
EVENT_COLORS = {"sensor_fault": "tab:orange",
                "regime_change": "tab:green",
                "asset_fault": "tab:red"}


def run_all(seed=7):
    sim = simulate(dt=DT, seed=seed)
    print(f"simulated {len(sim.t)} steps "
          f"({sim.t[-1]/3600:.1f} h replay, {int(sim.cycle_start.sum())} cycles)")
    for e in sim.events:
        print(f"  injected {e.kind:14s} @ step {e.step_start:6d}  ({e.detail})")

    runs = {}
    for name, twin in [
        ("static", StaticTwin(dt=DT)),
        ("ukf_nodisc", SyncEngine(dt=DT, use_discrepancy=False)),
        ("livetwin", SyncEngine(dt=DT, use_discrepancy=True)),
    ]:
        t0 = time.time()
        hist, alarms = twin.run(ReplayStream.from_sim(sim))
        wall = time.time() - t0
        m = evaluate(hist, alarms, sim, DT, burn_in=800)  # post-commissioning
        m["wall_s"] = round(wall, 1)
        m["steps_per_s"] = round(len(sim.t) / wall, 0) if wall > 0 else None
        runs[name] = {"hist": hist, "alarms": alarms, "metrics": m}
        print(f"\n[{name}]  ({wall:.1f}s, {len(alarms)} alarms)")
        for k, v in m.items():
            print(f"    {k:32s} {v}")
        for a in alarms:
            print(f"    alarm @ step {a.step:6d}: {a.label:16s} ({a.detail})")
    return sim, runs


def _event_spans(ax, sim, n):
    for e in sim.events:
        ax.axvline(e.step_start, color=EVENT_COLORS[e.kind], ls="--", lw=1.2,
                   alpha=0.8)


def plot_health(sim, runs):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x = np.arange(len(sim.t))

    for ax, key, truth, scale, unit in [
        (axes[0], "Q", sim.Q, 1.0, "capacity Q [Ah]"),
        (axes[1], "R0", sim.R0, 1e3, "resistance R0 [mOhm]"),
    ]:
        ax.plot(x, truth * scale, "k-", lw=2, label="hidden truth")
        for name, style in [("static", "C7:"), ("ukf_nodisc", "C1-"),
                            ("livetwin", "C0-")]:
            h = runs[name]["hist"]
            ax.plot(x, h[key] * scale, style, lw=1.4, label=name)
            if name == "livetwin":
                lo = (h[key] - 1.645 * h[key + "_std"]) * scale
                hi = (h[key] + 1.645 * h[key + "_std"]) * scale
                ax.fill_between(x, lo, hi, color="C0", alpha=0.18,
                                label="livetwin 90% CI")
        _event_spans(ax, sim, len(x))
        ax.set_ylabel(unit)
        ax.legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_xlabel("replay step")
    axes[0].set_title(
        "Hidden-health tracking: sensor bias (orange), regime change (green), "
        "abrupt R0 fault (red)")
    fig.tight_layout()
    fig.savefig(RESULTS / "health_tracking.png", dpi=140)
    plt.close(fig)


def plot_attribution(sim, runs):
    h = runs["livetwin"]["hist"]
    alarms = runs["livetwin"]["alarms"]
    x = np.arange(len(sim.t))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(x, sim.current, lw=0.4, color="0.4")
    axes[0].set_ylabel("input current [A]")

    nu_norm = h["nu"] / np.sqrt(h["S"])
    axes[1].plot(x, nu_norm, lw=0.4, color="C0")
    axes[1].set_ylim(-8, 8)
    axes[1].set_ylabel("normalized innovation")

    axes[2].plot(x, h["cusum"], lw=0.8, color="C3")
    axes[2].axhline(40.0, color="k", ls=":", lw=1)
    axes[2].set_ylabel("CUSUM stat")
    axes[2].set_xlabel("replay step")

    for ax in axes:
        _event_spans(ax, sim, len(x))
    for a in alarms:
        axes[2].annotate(a.label, xy=(a.step, 40.0), xytext=(a.step, 55),
                         fontsize=8, rotation=45,
                         color=EVENT_COLORS.get(a.label, "k"),
                         arrowprops=dict(arrowstyle="->", lw=0.8))
    axes[0].set_title("Drift detection & attribution (LiveTwin)")
    fig.tight_layout()
    fig.savefig(RESULTS / "attribution_timeline.png", dpi=140)
    plt.close(fig)


def plot_discrepancy(sim, runs):
    from livetwin.sync.engine import SyncEngine  # rebuilt engine for final theta
    # re-run cheaply is wasteful; instead reconstruct from stored magnitude +
    # re-fit: simpler — run one more engine and keep it
    eng = SyncEngine(dt=DT, use_discrepancy=True)
    from livetwin.replay import ReplayStream
    eng.run(ReplayStream.from_sim(sim))
    s = np.linspace(0.2, 1.0, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(s, ocv_error(s) * 1e3, "k-", lw=2,
            label="true model-form error  OCV_true - OCV_twin")
    ax.plot(s, [eng.disc.predict(x) * 1e3 for x in s], "C0--", lw=2,
            label="learned discrepancy  d(s)  (end of run)")
    ax.set_xlabel("SOC")
    ax.set_ylabel("voltage [mV]")
    ax.set_title("Discrepancy channel: measured (not silently absorbed) model error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "discrepancy_channel.png", dpi=140)
    plt.close(fig)


def main():
    sim, runs = run_all()
    plot_health(sim, runs)
    plot_attribution(sim, runs)
    plot_discrepancy(sim, runs)

    metrics = {name: r["metrics"] for name, r in runs.items()}
    metrics["_events"] = [
        {"kind": e.kind, "step": e.step_start, "detail": e.detail}
        for e in sim.events
    ]
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nresults written to {RESULTS}")


if __name__ == "__main__":
    main()
