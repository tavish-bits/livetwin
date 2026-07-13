# LiveTwin — WP1/WP2 core implementation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21308350.svg)](https://doi.org/10.5281/zenodo.21308350)

## Citing

If you use this software or the benchmark protocol, please cite it via the
all-versions DOI [10.5281/zenodo.21308350](https://doi.org/10.5281/zenodo.21308350)
(v0.1.0: [10.5281/zenodo.21308351](https://doi.org/10.5281/zenodo.21308351));
citation metadata is in `CITATION.cff`.

**Status (July 2026):** battery testbed (synthetic; development + held-out
validation Monte Carlo campaigns) and N-CMAPSS DS01 turbofan testbed
(high-fidelity engine simulation under real recorded flight conditions,
6 units, classical gas-path KF external baseline) complete; full Paper 1
draft in `paper/paper.pdf` (12 pp).

Held-out validation (frozen config, fresh seeds, `run_montecarlo.py --val`):
headline results replicate — bias +0.010 vs +0.040 Ah, coverage 0.93, zero
false alarms, 100% abrupt-fault detection; sensor-fault detection 80%
(dev: 95%) — reported honestly as small-bias sensitivity near noise floor.
Classical gas-path EKF baseline (same model/calibration): tracking 0.039%
vs our 0.027%, but coverage 0.32 vs 0.96 and injected faults silently
absorbed (0/6 detected, 3× health excursion) — the methodology gap the
benchmark exists to measure.

## N-CMAPSS DS01 results (real flight data, leave-one-unit-out)

Physics-structured gray-box twin (per-unit operating-point map + fleet
difference-calibrated health sensitivities), flight-aggregated health
updates, quarantined per-step fault diagnosis. Health = HPT efficiency
modifier vs hidden truth, referenced to commissioning:

| metric | static twin | **LiveTwin** |
|---|---|---|
| health RMSE [% eff] | 0.533 | **0.027** (0.023–0.033 across units) |
| late bias [% eff] | +0.961 | **+0.018** |
| coverage90 / width | — | **0.96 / 0.13%** |
| degradation confirmed | never | flights 13–34 (4/6 before the hs onset flag) |
| injected T48 fault | — | **6/6 detected & correctly attributed**, median 605 s, health excursion ≤0.056% |

Reproduce: `python run_ncmapss.py && python plot_ncmapss.py` (needs
`data/N-CMAPSS_DS01-005.h5`). Figure: `results/turbofan_tracking_grid.png`.
Key additional findings: fleet-level calibration must use difference
regression (level regression inherits co-drifting model error → inflated
sensitivities → silently under-estimated degradation on every unit);
δ↔channel mutual exclusion prevents limit cycles; flight-level aggregation
substitutes structurally for the quarantine mechanism (null ablation) and
removes within-flight residual autocorrelation from health updates.

---

## Battery testbed (WP1/WP2 original core)

Working implementation of the first two work packages of **Project LiveTwin**
(self-synchronizing, uncertainty-aware digital twins; NASSCOM DeepTech PS#05 —
see `05_ai_enabled_digital_twin_industrial_operations.md`). Built and validated
on the battery testbed first, per §5.2 of the plan: simulation with known
ground truth before real data (§8, identifiability risk mitigation).

## What is implemented

| Plan item | Module |
|---|---|
| Physics core + ground-truth simulator (§5.2) | `livetwin/physics/battery.py` — Thevenin equivalent circuit, hidden health states (capacity fade Q, resistance growth R0), injectable events: sensor bias, duty-cycle regime change, abrupt R0 fault. The twin's OCV curve is deliberately mismatched (low-order fit, O(10 mV) structured error) so model-form discrepancy exists. |
| Streaming replay harness (§11.2) | `livetwin/replay.py` — dataset → timestamped feed → kernel API; the kernel never sees the future or the hidden truth. |
| Sync engine: joint state–parameter estimation (§5.3, RQ1) | `livetwin/sync/ukf.py` + `livetwin/sync/engine.py` — augmented-state UKF over [SOC, V_RC, Q, R0]; health parameters as slow states. |
| Model-discrepancy channel (§5.3) | `livetwin/sync/discrepancy.py` — online RLS in a SOC-only basis; absorbs and *measures* OCV model error instead of letting it corrupt health estimates. |
| Drift attribution (§5.3) | `livetwin/sync/attribution.py` — CUSUM detection + diagnosis window; classifies asset fault / sensor fault / regime change / model inadequacy, each triggering a different gated response. |
| Sync-quality benchmark metrics (§5.3, Paper 1 evaluation spec) | `livetwin/metrics.py` — hidden-health tracking RMSE and late bias, 90% interval coverage and width, detection delay, false-alarm rate. Deliberately *not* RUL accuracy. |
| UQ ledger (first slice of §5.4) | in `engine.py` — reported health uncertainty = filter posterior ⊕ systematic model-error term measured from rest-step innovation excess, decomposed and logged per step. |
| End-to-end demo + baselines | `run_demo.py`; verification suite in `tests/`. |

## Results — Monte Carlo campaign (20 randomized scenarios × 3 methods)

Randomized per scenario: event placements, sensor-bias magnitude/sign
(±10–30 mV), regime amplitude (×1.3–1.8), R0 jump (10–25 mΩ), fade rate,
sensor noise. Mean ± std across scenarios (`run_montecarlo.py`,
`results/montecarlo.json`, figure: `results/montecarlo_summary.png`):

| metric | static twin | UKF, no channel | **LiveTwin** |
|---|---|---|---|
| capacity RMSE [Ah] | 0.148 ±0.019 | 0.064 ±0.009 | **0.050 ±0.010** |
| capacity late bias [Ah] | +0.233 | +0.038 ±0.007 | **+0.009 ±0.008** |
| resistance RMSE [mΩ] | 14.4 | 1.89 ±0.37 | **1.85 ±0.39** |
| 90% coverage Q / R0 | — | 0.85 / 0.99 | **0.95 / 0.99** |
| 90% interval width Q [Ah] | — | 0.165 | **0.151** |
| sensor-fault detection | 0% | 90% (md 65 s) | **95% (md 90 s)** |
| abrupt-fault detection | 0% | 95% (md 180 s) | **100% (md 190 s)** |
| regime-change detection | 0% | 85% | 85% |
| false alarms [/h] | — | 0.010 | **0.000** |
| throughput | — | ~7900 steps/s | ~3000 steps/s (30× real time) |

The identifiability headline (§8/§9 claim): without the discrepancy channel,
OCV model error leaks into the capacity estimate (+0.038 Ah late bias, ~1.5%
of nameplate, consistently across all 20 scenarios); with the channel the
bias is 4.5× smaller, intervals are calibrated (0.95 vs 0.85) *and* narrower,
and the learned d(s) matches the true OCV error to ~3 mV mean — the model
error is *measured, not hidden* (`results/discrepancy_channel.png`).
Single-scenario demo detail: `run_demo.py`, `results/metrics.json`.

## Design findings worth carrying into Paper 1

These emerged from ground-truth experiments and are exactly the §3/§8 open
problems the plan targets:

1. **Continuous discrepancy adaptation is unstable.** A slow positive-feedback
   loop (health error → SOC error → residual → channel update → more health
   error) lets d(s) steal degradation signal. Fix: the channel is frozen in
   operation and reopens only when attribution says model inadequacy —
   *attribution-gated adaptation* is the identifiability mechanism.
2. **Commissioning must be open-loop.** Fitting d(s) on filtered residuals
   lets the filter hide part of the model error in its state estimate first;
   fitting on open-loop (coulomb-counting) residuals at nameplate health
   recovers the true error shape. Commissioning also has to be short: the
   asset degrades measurably within a few cycles, tilting d(s).
3. **Basis/excitation separation.** The discrepancy basis is SOC-only and,
   in operation, updates only at rest steps where the R0·I signature
   vanishes — resistance drift structurally cannot leak into d(s).
4. **Filter posteriors are overconfident under model error** (systematic, not
   white). The ledger's rest-step innovation-excess term restores honest
   intervals (Q coverage 0.36 → 0.95). Interval calibration must be a
   first-class benchmark metric, as the plan argues.
5. **Attribution needs a diagnosis window.** Classifying on pre-fault-dominated
   windows at near-constant current mislabels events; collecting ~120 fresh
   post-trigger samples spanning the duty cycle (pulses and rests) separates
   slope-type (asset) from bias-type (sensor) signatures reliably.
6. **Diagnosis requires quarantine.** An adaptive filter absorbs a sensor bias
   into health states within tens of steps, reshaping the very innovations
   the classifier needs — a half-absorbed bias regresses as a slope (asset)
   signature. Dead-reckoning during the diagnosis window (measurement updates
   suppressed, health and channel frozen) preserves the raw fault signature:
   sensor-fault attribution went from 25% to 95% across the Monte Carlo
   campaign, and health estimates no longer swing during misdiagnosis.
7. **A rest-step CUSUM adds a cheap second detection channel.** At |I| ≈ 0 the
   R0·I signature vanishes, so a CUSUM restricted to rest samples is
   sensitive to sensor bias and OCV inadequacy while structurally blind to
   resistance faults — useful excitation-based hypothesis separation for
   free.

## Known limitations (honest per §8)

- Commissioning assumes nameplate health is correct (fresh asset). Joint
  health + discrepancy identification at unknown initial health is open —
  flagged for WP2 proper.
- In the ~10–20 steps between fault onset and CUSUM trigger, health
  adaptation briefly chases the bias before quarantine engages — bounded but
  visible.
- Regime-change detection sits at 85%: smaller amplitude shifts (×1.3) fall
  under the 30% input-RMS threshold. Threshold vs sensitivity trade to sweep.
- Q-sensitivity constant `G_Q` in the ledger is a testbed-specific estimate;
  a time-varying sensitivity would tighten intervals further.
- 20 scenarios, one testbed. Cross-asset generality (RQ5) still requires the
  turbofan and bearing tasks.

## Usage

```bash
pip install -r requirements.txt
python run_demo.py               # single-scenario demo + 3 plots, ~10 s
python run_montecarlo.py 0 20    # MC campaign (batchable: [start end))
python run_montecarlo.py --aggregate && python plot_montecarlo.py
python -m pytest tests/          # 10 tests: components, benchmark, identifiability
```

## Documents

- `docs/benchmark_protocol.md` — benchmark protocol v0.1 (Paper 1 evaluation
  section draft, per plan §11.4).

## Next steps (per plan §5/§11)

Turbofan testbed (N-CMAPSS-aligned 0D cycle model with module-health
parameters) as the flagship reference task — needs a decision on pyCycle vs
in-house core, and N-CMAPSS data access; bearing testbed; WP3
fusion-architecture comparison on top of the UQ ledger; scenario axis for
wrong initial health (commissioning robustness).
