"""Figures for the N-CMAPSS DS01 study."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from livetwin.data.ncmapss import extract_unit

H5 = "/sessions/intelligent-trusting-curie/mnt/EP2/data/N-CMAPSS_DS01-005.h5"
CACHE = "/tmp/ep2/cache"
RESULTS = Path(__file__).parent / "results"
Z90 = 1.645


def tracking_grid():
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=False)
    for u, ax in zip(range(1, 7), axes.ravel()):
        ud = extract_unit(H5, u, stride=10, cache_dir=CACHE)
        z = np.load(RESULTS / f"turbofan_track_u{u}_livetwin.npz")
        d0 = ud.theta[ud.cycle <= 10, 6].mean()
        truth = ud.theta[z["step_end"].astype(int), 6] - d0
        fl = z["flight"]
        est, sd = z["delta"] * 100, z["delta_std"] * 100   # percent
        ax.plot(fl, truth * 100, "k-", lw=2, label="hidden truth")
        ax.plot(fl, est, "C0-", lw=1.2, label="LiveTwin estimate")
        ax.fill_between(fl, est - Z90 * sd, est + Z90 * sd,
                        color="C0", alpha=0.25, label="90% CI")
        onset = ud.events[0]["cycle"]
        ax.axvline(onset, color="tab:red", ls="--", lw=1.2)
        ax.axvspan(0, 10, color="0.85", alpha=0.6)
        ax.set_title(f"unit {u}  (onset flight {onset})", fontsize=9)
        ax.set_xlabel("flight")
        if u in (1, 4):
            ax.set_ylabel("HPT efficiency delta [%]")
        if u == 1:
            ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("N-CMAPSS DS01: hidden-health tracking vs flight-record truth "
                 "(leave-one-unit-out calibration; grey = commissioning)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "turbofan_tracking_grid.png", dpi=140)
    plt.close(fig)


def summary_table():
    rows = json.load(open(RESULTS / "turbofan_results.json"))
    nat = {m: [r for r in rows if r["method"] == m and r["scenario"] == "natural"]
           for m in ["static", "noquar", "livetwin"]}
    inj = {m: [r for r in rows if r["method"] == m and r["scenario"] == "injected"]
           for m in ["noquar", "livetwin"]}
    lines = []
    lines.append(f"{'metric':40s} {'static':>12s} {'noquar':>12s} {'livetwin':>12s}")
    def agg(d, key, f="%.5f", fn=np.nanmean):
        vals = []
        for m in ["static", "noquar", "livetwin"]:
            if m in d:
                v = [r[key] for r in d[m] if r.get(key) is not None]
                vals.append((f % fn(v)) if v else "--")
            else:
                vals.append("--")
        return vals
    for key, f in [("rmse", "%.5f"), ("late_bias", "%+.5f"),
                   ("coverage90", "%.2f"), ("width90", "%.4f")]:
        v = agg(nat, key, f)
        lines.append(f"{key:40s} {v[0]:>12s} {v[1]:>12s} {v[2]:>12s}")
    for m in ["noquar", "livetwin"]:
        det = sum(1 for r in inj[m] if r.get("inject_detected"))
        dl = [r["inject_delay_steps"] for r in inj[m] if r.get("inject_delay_steps") is not None]
        exc = [r.get("inject_delta_excursion") for r in inj[m]
               if r.get("inject_delta_excursion") is not None]
        lines.append(f"inject[{m}]: detected {det}/6, median delay "
                     f"{np.median(dl)*10:.0f}s, max excursion {max(exc):.5f}")
    txt = "\n".join(lines)
    (RESULTS / "turbofan_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    tracking_grid()
    summary_table()
    print("figures written")
