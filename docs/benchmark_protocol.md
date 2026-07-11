# Twin Synchronization Quality: Benchmark Protocol v0.1

*Draft evaluation section for Paper 1 (plan §5.3, §9.2, §11.4). Reference
implementation: `livetwin/metrics.py`; battery reference task:
`livetwin/physics/battery.py` + `run_montecarlo.py`.*

## 1. Motivation and scope

Existing PHM benchmarks score *prediction accuracy* (RUL error on N-CMAPSS
and similar). None scores *synchronization quality*: whether a continuously
updated twin (i) tracks the asset's hidden health state, (ii) is honest about
its uncertainty, (iii) notices when reality and model diverge, and (iv)
correctly attributes the divergence. This protocol defines those four axes.
RUL accuracy is reported only as a sanity check, never as the headline.

## 2. Problem setting and notation

An asset with hidden health parameters θ(t) (slowly varying, occasionally
jumping) produces measurements z_k under known inputs u_k at times t_k. A
*twin* consumes the stream {(t_k, u_k, z_k)} causally (no future access, no
truth access) and emits at every step: a health estimate θ̂_k, a predictive
std σ̂_k per health parameter, and an optional stream of alarms
(t_alarm, label), label ∈ {asset_fault, sensor_fault, regime_change,
model_inadequacy}.

Evaluation requires ground truth θ(t) and the injected event log — hence
simulation-first (with deliberate twin model-form error) or instrumented lab
rigs. A burn-in prefix (commissioning) is excluded from scoring; its length
must be reported.

## 3. Event injection protocol

Each scenario contains, in randomized order/placement within guard bands:

1. **Continuous degradation** — always on; the twin must track it *without*
   alarming (it is nominal behavior).
2. **Abrupt asset fault** — step change in a health parameter (here: R0 jump
   of 10–25 mΩ). Correct label: `asset_fault`.
3. **Sensor fault** — additive measurement bias (here: ±10–30 mV for 100–220
   steps), sign randomized. Correct label: `sensor_fault`. Health estimates
   must not permanently absorb it.
4. **Regime change** — a shift in the *known input* statistics (here: duty
   amplitude ×1.3–1.8). Correct label: `regime_change`; this is benign and
   must not corrupt health estimates.

Model-form error is built into the twin by construction (here: low-order OCV
fit, O(10 mV) structured error) so that the "model inadequacy" hypothesis is
always live.

## 4. Metrics (the benchmark card)

Per health parameter θ_i, over scored steps k > burn-in, N scenarios:

**M1 — Hidden-health tracking.**
RMSE_i = sqrt(mean_k (θ̂_i,k − θ_i,k)²), and **late bias**
b_i = mean over the final window (default: last 3000 steps or final quarter)
of (θ̂_i,k − θ_i,k). Late bias is reported *signed*; it is the primary
identifiability diagnostic — systematic model error leaking into health
estimates shows up here even when RMSE looks acceptable.

**M2 — Interval calibration.**
Coverage_i = fraction of scored steps with |θ_i,k − θ̂_i,k| ≤ z_90 σ̂_i,k
(z_90 = 1.645), target 0.90, and mean interval **width** 2 z_90 mean(σ̂_i,k).
Coverage without width is gameable (infinite intervals); both are mandatory.

**M3 — Detection delay.**
For each injected discrete event: delay = t_first_correct_alarm − t_inject,
where the alarm must carry the *correct label* and fall within a detection
horizon (default 1200 steps). Misses are reported as detection rate < 1, and
delays are aggregated by median over detected cases (delays are heavy-tailed;
means mislead).

**M4 — False-alarm rate.**
Alarms outside every event guard window (default: event start + 1200 steps),
normalized per operating hour. Continuous degradation periods count toward
exposure time — a twin that alarms on nominal aging fails here.

**M5 — Attribution accuracy.**
Confusion matrix over labels for alarms within guard windows. (M3 already
penalizes wrong labels via the correct-label requirement; M5 localizes *what*
was confused with what.)

## 5. Reporting format

Results are reported as mean ± std over ≥20 randomized scenarios (a fixed
meta-seed generates scenario draws; per-scenario replays are identical across
methods). Mandatory baselines:

- **static** — the twin never updated after commissioning (industry status
  quo; lower bound),
- **no-discrepancy variant** of the method under test (ablation isolating
  the model-error handling mechanism).

Compute cost (steps/s relative to replay rate) accompanies every entry:
sub-real-time twins are not "live" twins.

## 6. Reference task v0.1 (battery)

Thevenin cell, hidden θ = (Q, R0); accelerated aging (8–12% fade over 60
cycles, 20–40% R0 growth); pulsed discharge duty with rests; measurement =
terminal voltage (σ = 2–4 mV); events per §3; dt = 10 s; ~19k steps per
scenario; burn-in = 800 steps including a 300-step commissioning phase at
nameplate health. Exact draw distributions: `run_montecarlo.py::draw_scenario`.

Planned extensions: turbofan reference task (N-CMAPSS-aligned, hidden module
efficiencies/flow capacities) and bearing task (PRONOSTIA-aligned, defect
amplitude) — same card, same protocol (plan RQ5).

## 7. Known gaps in v0.1

- Single-sensor observability only; multi-sensor attribution (redundancy
  tests) not yet specified.
- Commissioning assumes nameplate health; the protocol does not yet score
  robustness to wrong initial health (planned as a scenario axis).
- Sensitivity constants used in uncertainty ledgers are testbed-specific;
  the protocol scores outcomes (M2), not mechanisms — intentionally.
- No prescriptive-layer scoring (cost-weighted decision regret); reserved
  for the WP5 extension of the card.
