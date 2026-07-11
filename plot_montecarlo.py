"""Aggregate view of the Monte Carlo campaign -> table + summary figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).parent / "results"
METHODS = ["static", "ukf_nodisc", "livetwin"]
COLORS = {"static": "0.6", "ukf_nodisc": "C1", "livetwin": "C0"}


def load():
    rows = json.load(open(RESULTS / "montecarlo.json"))["rows"]
    by = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    return by


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def detrate(rows, key):
    vals = [r[key] for r in rows]
    det = [v for v in vals if v is not None]
    return len(det) / len(vals), (np.median(det) if det else float("nan"))


def main():
    by = load()
    print(f"{'metric':34s}" + "".join(f"{m:>16s}" for m in METHODS))
    summary = {}
    for key, fmt in [
        ("rmse_Q_Ah", "%.3f"), ("bias_Q_late_Ah", "%+.4f"),
        ("rmse_R0_mOhm", "%.2f"), ("bias_R0_late_mOhm", "%+.3f"),
        ("coverage90_Q", "%.2f"), ("coverage90_R0", "%.2f"),
        ("width90_Q_Ah", "%.3f"), ("width90_R0_mOhm", "%.2f"),
        ("false_alarms_per_hour", "%.3f"),
    ]:
        line = f"{key:34s}"
        for m in METHODS:
            v = col(by[m], key)
            mu, sd = np.nanmean(v), np.nanstd(v)
            line += f"  {fmt % mu} ±{fmt % sd}".rjust(16)
            summary.setdefault(m, {})[key] = [float(mu), float(sd)]
        print(line)
    for ev in ["sensor_fault", "regime_change", "asset_fault"]:
        key = f"detect_{ev}_delay_s"
        line = f"{key:34s}"
        for m in METHODS:
            rate, med = detrate(by[m], key)
            line += f"  {int(rate*100):3d}% md {med:.0f}s".rjust(16)
            summary.setdefault(m, {})[key] = [float(rate), float(med)]
        print(line)
    json.dump(summary, open(RESULTS / "montecarlo_summary.json", "w"), indent=2)

    # ---- figure: the identifiability + calibration story across scenarios
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    ax = axes[0]
    for j, m in enumerate(METHODS):
        v = col(by[m], "bias_Q_late_Ah")
        x = np.full_like(v, j) + np.random.default_rng(0).uniform(-.08, .08, len(v))
        ax.plot(x, v, "o", ms=5, alpha=0.6, color=COLORS[m])
        ax.plot([j-.2, j+.2], [np.mean(v)]*2, "-", lw=2.5, color=COLORS[m])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(METHODS, fontsize=8)
    ax.set_ylabel("late capacity bias [Ah]")
    ax.set_title("model error leaking into health\n(20 scenarios; 0 = ideal)",
                 fontsize=9)

    ax = axes[1]
    for m in METHODS[1:]:
        cq = col(by[m], "coverage90_Q")
        cr = col(by[m], "coverage90_R0")
        ax.plot(cq, cr, "o", ms=6, alpha=0.6, color=COLORS[m], label=m)
    ax.axvline(0.9, color="k", ls=":", lw=1); ax.axhline(0.9, color="k", ls=":", lw=1)
    ax.set_xlabel("coverage90 Q"); ax.set_ylabel("coverage90 R0")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("interval calibration\n(target: 0.90 crosshair)", fontsize=9)

    ax = axes[2]
    width = 0.35
    for j, m in enumerate(METHODS[1:]):
        rates, meds = [], []
        for ev in ["sensor_fault", "regime_change", "asset_fault"]:
            rate, med = detrate(by[m], f"detect_{ev}_delay_s")
            rates.append(rate)
        xs = np.arange(3) + (j - 0.5) * width
        ax.bar(xs, rates, width, color=COLORS[m], alpha=0.8, label=m)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["sensor\nfault", "regime\nchange", "asset\nfault"],
                       fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_ylabel("detection rate (correct label)")
    ax.legend(fontsize=8)
    ax.set_title("event detection & attribution", fontsize=9)

    fig.tight_layout()
    fig.savefig(RESULTS / "montecarlo_summary.png", dpi=140)
    print("figure written")


if __name__ == "__main__":
    main()
