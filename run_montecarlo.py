"""Monte Carlo evaluation campaign for the sync benchmark (Paper 1 evidence).

Randomizes, per scenario: event placements, sensor-bias magnitude and sign,
regime amplitude, abrupt-fault magnitude, fade rate, and sensor noise. Runs
the three methods on identical replays and aggregates the benchmark card.

Usage: python run_montecarlo.py [start] [end]     # scenarios [start, end)
Appends one JSON line per (scenario, method) to results/mc_rows.jsonl;
`python run_montecarlo.py --aggregate` merges into results/montecarlo.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from livetwin.metrics import evaluate
from livetwin.physics.battery import simulate
from livetwin.replay import ReplayStream
from livetwin.sync.engine import StaticTwin, SyncEngine

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
DT = 10.0


def draw_scenario(rng, seed):
    return dict(
        dt=DT,
        seed=seed,
        n_cycles=60,
        sensor_fault_cycle=int(rng.integers(15, 26)),
        sensor_bias=float(rng.choice([-1, 1]) * rng.uniform(0.010, 0.030)),
        sensor_fault_len=int(rng.integers(100, 220)),
        regime_change_cycle=int(rng.integers(30, 39)),
        regime_amp=float(rng.uniform(1.3, 1.8)),
        asset_fault_cycle=int(rng.integers(42, 51)),
        r0_jump=float(rng.uniform(0.010, 0.025)),
        fade_total=float(rng.uniform(0.08, 0.12)),
        r0_growth=float(rng.uniform(0.2, 0.4)),
        noise_std=float(rng.uniform(0.002, 0.004)),
    )


N_TOTAL = 20    # fixed campaign size per split

# DEVELOPMENT split (meta-seed 2026, unit seeds 0..19): used while designing
# and tuning the method. VALIDATION split (meta-seed 77, unit seeds 100..119):
# run once with the frozen configuration; never used for tuning.
SPLITS = {"dev": (2026, 0, "mc_rows.jsonl", "montecarlo.json"),
          "val": (77, 100, "mc_rows_val.jsonl", "montecarlo_val.json")}


def scenario_params(i, split="dev"):
    """Deterministic scenario i regardless of batch boundaries."""
    meta_seed, seed0, _, _ = SPLITS[split]
    meta_rng = np.random.default_rng(meta_seed)
    params = None
    for j in range(i + 1):
        params = draw_scenario(meta_rng, seed=seed0 + j)
    return params


def run_batch(start, end, split="dev"):
    t0 = time.time()
    rows_file = SPLITS[split][2]
    with open(RESULTS / rows_file, "a") as f:
        for i in range(start, end):
            sim = simulate(**scenario_params(i, split))
            for name, twin in [
                ("static", StaticTwin(dt=DT)),
                ("ukf_nodisc", SyncEngine(dt=DT, use_discrepancy=False)),
                ("livetwin", SyncEngine(dt=DT, use_discrepancy=True)),
            ]:
                hist, alarms = twin.run(ReplayStream.from_sim(sim))
                m = evaluate(hist, alarms, sim, DT, burn_in=800)
                m["method"] = name
                m["scenario"] = i
                f.write(json.dumps(m) + "\n")
                f.flush()
            print(f"scenario {i} done ({time.time()-t0:.0f}s)", flush=True)


def aggregate(split="dev"):
    _, _, rows_file, out_file = SPLITS[split]
    rows = [json.loads(l) for l in open(RESULTS / rows_file)]
    # de-duplicate on (scenario, method), last write wins
    dedup = {(r["scenario"], r["method"]): r for r in rows}
    rows = list(dedup.values())
    out = {"n_scenarios": len({r["scenario"] for r in rows}), "rows": rows}
    with open(RESULTS / out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{split}] aggregated {len(rows)} rows, {out['n_scenarios']} scenarios")


if __name__ == "__main__":
    split = "val" if "--val" in sys.argv else "dev"
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--aggregate" in sys.argv:
        aggregate(split)
    else:
        start = int(args[0]) if args else 0
        end = int(args[1]) if len(args) > 1 else N_TOTAL
        run_batch(start, end, split)
