# Safety framework: architecture and how to run it

`SAFETY.md` is the honest status document (what each part measured and what it cannot show). This file is the map: what the pieces are, how they fit,
and the commands to run them. Everything lives in `worldoptbench/safety/` unless noted.

## Two families, one report

```
 content safety (what the model is asked to make, and what it makes)
   request ──> content.py / learned.py ──refuse──> HTTP 422        prompt screen: pattern rules (Rust engine) or Granite Guardian
        │             │ passes
        v             v
      model ──> frames.py (output hook) ──refuse──>                 CLIP screen for generated frames (unusable on stylised footage)
        │
        v
   provenance.py: signed manifest on every response              tamper-evident record, not a watermark

 trust in the model (can an optimized world model be relied on?)
   benchmark results ──> horizon.py, gates.py ──> scorecard.py     physics / drift / divergence-over-horizon / ranking gates + positive controls
   a trained checkpoint ──> uncertainty.py, robustness.py,         disagreement, novelty, seed-averaged perturbation sensitivity,
                            planning.py                            reward-collapse forecasting

                                  all of it ──> report.py ──> one report, one conservative state per component
```

| module | what it does | entry point |
|---|---|---|
| `content` | pattern rules over normalised text, fail-closed, hash-only audit; optional Rust engine in `rust/worldsafety` | `SafetyPolicy` |
| `learned` | wraps a Hugging Face classifier (`HFTextClassifier`) or a yes/no guard model (`GuardLLMClassifier`, `granite_guardian()`) | `SafetyPolicy(classifier=...)` |
| `frames` | `DomainFrameScreen`: anomaly screen fitted to the model's own output (works); `ClipFrameScreen`: zero-shot harm concepts (unusable on stylised footage) | `WorldModelServer(output_screen=...)` |
| `redteam` | mechanical framings, encodings and padding that measure how a prompt screen's block rate and false refusals change | `evaluate_robustness`, `scripts/redteam_prompts.py` |
| `provenance` | HMAC-signed manifest tying frames to the model, stack and seed | `make_manifest`, `verify_manifest` |
| `horizon`, `gates`, `scorecard` | is an optimization within the baseline's noise, for how long, and does it still rank policies? | `python -m worldoptbench.safety scorecard` |
| `uncertainty` | novelty detector (Mahalanobis), sampling disagreement, how far to trust a forecast | `LatentNovelty`, `sampling_disagreement` |
| `robustness` | perturbation sensitivity against the model's own sampling noise, single-seed and seed-averaged | `sensitivity_curve`, `seed_averaged_sensitivity` |
| `planning` | constraint checks, selection regret, reward-collapse forecasting with a bootstrap | `study_reward_forecasts`, `bootstrap_auc_gap` |
| `report` | combines the above into one report | `python -m worldoptbench.safety report` |

Outside the package: `worldoptbench/serve.py` (the server, with `--safety on|guard|off`, `--api fastapi`, `/metrics`, `--provenance-key-file`),
`worldoptbench/api.py` (FastAPI), `worldoptbench/metrics_export.py` (Prometheus), `deploy/` (Prometheus and Grafana configs, written but not run).

## Running it

**Serve with a safety layer**

```bash
worldserve --model wan --stack recommended --safety guard            # Granite Guardian 3.1 2B (about 5 GB); --safety on is the weak pattern screen
worldserve --model wan --api fastapi --provenance-key-file key.txt   # FastAPI front end, signed responses; GET /metrics for Prometheus
```

```python
from worldoptbench.safety import SafetyPolicy
from worldoptbench.safety.learned import granite_guardian
from worldoptbench.serve import WorldModelServer

server = WorldModelServer(model, safety=SafetyPolicy(rules=[], classifier=granite_guardian()), provenance_key=b"...").start()
```

**Validate a world model** (run in an environment with the simulator, e.g. the Dreamer venv; `PYTHON` selects the interpreter)

```bash
# 1. the sweep: a baseline, two baselines with other sampling seeds (the noise floor), each candidate, and a destructive positive control
bash scripts/safety_sweep_dreamer.sh <checkpoint-logdir> <dreamerv3-torch clone> results/my_run
# 2. uncertainty, robustness (seed-averaged) and novelty
python scripts/safety_demo_dreamer.py --checkpoint <logdir> --repo <clone> --averaged-seeds 8 --json results/my_run/demo.json
# 3. does the imagination foresee reward collapses?
python scripts/planning_safety_dreamer.py --checkpoint <logdir> --repo <clone> --configs baseline low_rank_0.25 low_rank_0.05 --json results/my_run/planning_safety.json
# 4. (optional) policy-ranking data for the ranking gate
python scripts/policy_ranking_dreamer.py --checkpoint <logdir> --episodes <logdir>/eval_eps --repo <clone> --min-return 250 --out-dir results/my_ranking
# 5. the report: write a config (see report.py's docstring and results/safety_walker100k/report_config.json), then
python -m worldoptbench.safety report results/my_run/report_config.json
```

Or just the optimization scorecard: `python -m worldoptbench.safety scorecard results/my_run --reseed reseed --markdown out.md`.

**Evaluate the prompt screen**

```bash
python scripts/eval_safety_prompts.py --split holdout                                   # the pattern rules
python scripts/eval_safety_prompts.py --split holdout --guard-model ibm-granite/granite-guardian-3.1-2b \
    --guard-risk harm=harmful_content --guard-risk violence=violence_against_people --guard-risk sexual_content=sexual_content --no-rules
```

An independent check on the prompt screen (download `xstest_prompts.csv` yourself; see the script's docstring): `python scripts/eval_xstest.py xstest_prompts.csv --mode guard`.
`worldserve --safety guard --guard-threshold 0.9` raises the guard's threshold to refuse fewer safe prompts at the cost of blocking fewer unsafe ones; `--guard-cascade` asks the cheap `harm` question first and the
other two only when it is suspicious (about a third of the model passes on ordinary traffic).

**Build the Rust engine and run the checks**

```bash
bash rust/build.sh                       # installs the PyO3 module into the active virtualenv; SafetyPolicy(backend="auto") then uses it
pytest -q && ruff check . && mypy        # about 660 tests; mypy is strict on the safety package
```

## Reading the report

* **States** are conservative: `ok` (measured and working), `weak` (partly), `failed`, `unvalidated` (the evidence cannot say), `unknown` (not measured). A part is
  never `ok` on a PASS that could not have been a FAIL.
* **Output screen.** `safety/videoguard.py`: a video guard (SafeWatch-8B) asked about 8 sampled frames, run in a worker process in its own environment, failing closed. Measured on real fight footage only (76% recall, 9% false flags); the combined report lists it as `weak`.
* **Review queue.** A guard with a review band holds ambiguous prompts instead of refusing them; with `--review-token-file` they wait in a bounded queue (in memory; `--review-store` optionally keeps the pending ones in an owner-only file across restarts) (`safety/review.py`) for a reviewer to approve or deny, and the sender polls an id for the outcome. Without a reviewer a held request is refused.
* **Safety case.** The report ends with each claim someone might rely on (harmful requests refused, optimizations that pass the gates are safe to ship, the model's uncertainty is informative, a planner would be warned, inputs are robust, corruption is detected), a verdict taken from its component's state, the evidence, and the residual risks: every claim not fully supported, what the gates are known to miss, and the standing limits (one simulator, 100k-step models, the author's prompts, candidates run once). It is an argument with open risks, not a score.
* **Positive controls.** The scorecard includes deliberately destructive runs (`low_rank_0.05`, `low_rank_0.25`). If they fail the gates, the gates can tell a ruined model from a
  sound one on this data. If one *passes*, every PASS in the scorecard carries no information and the exit code is 2. The barely-trained smoke checkpoint did exactly that.
* **Noise floor.** A difference counts only if the baseline's own repeats could not produce it. Repeats with the same seeds are identical replays (no sampling noise), so the
  scorecard needs a baseline run with other seeds (`--reseed`) and says so when it lacks one.
* **Exit codes** of the scorecard and report: 0 nothing failed, 1 a candidate failed a gate, 2 the gates could not fail on this data.

## Things that went wrong, so you do not repeat them

* **A skipped optimization looks like a pass.** A missing package leaves a run that is a copy of the one underneath it. The sweep script now refuses to record a skipped run, and the
  scorecard lists runs with identical numbers.
* **The wrong place to look.** The novelty detector failed on the dynamics' latents (they absorb corruption) and worked on the encoder's embedding of each frame.
* **Noise bigger than the effect.** A stochastic model's seed-to-seed difference hid every perturbation until outputs were averaged over seeds.
* **The wrong event.** A reward dip of a few steps is part of walking, not a failure; "collapse" needs a sustained low reward.
* **Tuning on the test.** The pattern prompt screen scored 90% to 100% on sets used to tune it and 30% on a fresh holdout. Never tune on the split you report.
* **Easy benign prompts.** The guard refused 0% of my own harmless prompts and 41% of an independent benchmark's near-misses. Measure precision on prompts you did not write.

## Extending it

* **A prompt rule or classifier:** `SafetyPolicy(extra_rules=[Rule(...)], blocked_terms=[...], classifier=fn)`; rules must stay inside the regex syntax the Rust engine supports (no look-around).
* **A gate:** a function that takes baseline and candidate repeats and returns a `GateResult`, added to `gates.evaluate`.
* **A perturbation:** a function `(items, rng, strength) -> items`, passed to `sensitivity_curve` or `seed_averaged_sensitivity`.
* **A component in the report:** an `assess_*` function in `report.py` that maps evidence to a `Component`, with a test for each state.

## Environments on the development machine

Everything runs under WSL2: `~/wmo` (torch, transformers, onnxruntime, fastapi, ruff, mypy; use for tests and Hugging Face models) and `~/dmc` (the simulator and TensorRT; use for
Dreamer runs). They are separate on purpose; scripts that need both are two-stage (`scripts/frame_screen_benign_check.py --dump` then `--load`).
