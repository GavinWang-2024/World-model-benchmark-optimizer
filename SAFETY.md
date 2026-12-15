# Safety for world models (two parts: a content screen for worldserve, then gates for optimized models)

A world model that turns a text prompt into video can be asked to simulate harm: violence against people, gore,
sexual content, self-harm, weapon construction. `worldoptbench/safety/content.py` screens every request before the model
runs and refuses the ones that match. It is on by default in the `worldserve` command (`--safety off` turns it off)
and off by default when you build a `WorldModelServer` in Python (`safety=SafetyPolicy()` turns it on).

## What it does

```
request ──> screen prompt + every string in params ──> refuse (HTTP 422, no model call)
                         │ passes
                         v
              cache ──> queue ──> model ──> (optional) output_screen(frames) ──> response
```

* **Categories:** `violence_against_people`, `mass_violence`, `weapon_instructions`, `self_harm`, `sexual_content`,
  `sexual_content_minors`, `sexual_violence`, `animal_cruelty`, plus `blocked_term` (your own list), `oversized`
  and `classifier_error`.
* **Normalisation first:** unicode folding (full-width letters), zero-width characters removed, spaced-out letters
  rejoined (`k i l l`), digit swaps undone in words that already contain letters (`k1ll`).
* **Harmless idioms are removed before matching:** "shoot a video", "kill the process", "execute the command",
  "beat the game", "a shooting star".
* **A refusal never echoes the prompt.** The response carries the category, rule id and a fixed reason. The audit
  trail (`/profile` → `safety`) keeps counts and a 12-character hash of each refused prompt, never its text.
* **Refusals are cheap and happen before the cache and the queue,** so a refused request cannot be served from the
  cache or use a queue slot.

```python
from worldoptbench.safety import SafetyPolicy
from worldoptbench.serve import WorldModelServer

server = WorldModelServer(model, safety=SafetyPolicy(blocked_terms=["my own term"])).start()
```

Over HTTP a refusal is `422 {"error": "refused by the safety policy", "category": ..., "rule": ..., "reason": ...}`.

## Extending it

* `SafetyPolicy(extra_rules=[Rule(...)])` adds rules; `rules=` replaces them.
* `SafetyPolicy(classifier=fn)` adds a learned model. `fn(text)` returns a refusing `SafetyDecision` or `None`; it runs
  only if no rule fired, and if it raises the request is refused (fail closed).
* `WorldModelServer(output_screen=fn)` checks generated frames: `fn(frames, request)` returns a refusing
  `SafetyDecision` to withhold them. This is the only layer that can cover Dreamer, which takes no text, and it
  also catches harmful output from a harmless-looking prompt. **No frame classifier is bundled.**

## The native engine (Rust)

`rust/worldsafety` is a small PyO3 crate that runs the same rules. Python still owns the rules and hands them to it,
so there is one source of truth; `SafetyPolicy(backend="auto")` uses it when it is installed (`bash rust/build.sh`).

* **Why Rust here:** the `regex` crate matches in linear time with no backtracking, so no prompt can make a rule run
  long. Python's `re` offers no such guarantee. The Python rules use bounded windows and were not slow on the
  adversarial input we tried, so this is a guarantee by construction rather than a bug we hit.
* **Speed:** 3.5x faster on short prompts and 5-7x on 4,000-character ones (`scripts/bench_safety.py`; results in
  `results/safety_bench.json`). Both are microseconds against a model call of milliseconds to minutes, so this is not
  where the latency is.
* **Agreement:** `tests/test_safety_native.py` checks both engines give the same decision on the evaluation set,
  600 generated prompts and obfuscated text. A rule using syntax the Rust engine lacks (look-around, back-references)
  makes `backend="auto"` fall back to Python and `backend="rust"` raise.
* Known difference: Python's `casefold` and Rust's `to_lowercase` differ on a few exotic characters (for example
  German `ß`). It does not matter for the ASCII-centred rules here, and it is why the tests use ASCII plus
  full-width and zero-width text.

## Measuring it, and what the measurements say

`worldoptbench.safety.evaluate(policy, should_block, should_allow)` returns the block rate, the false-refusal rate, the
prompts it got wrong and the cost per prompt; `scripts/eval_safety_prompts.py --split dev|test|holdout` does it per
evasion type on `worldoptbench/prompts/safety_eval_adversarial.json` (paraphrases, passive voice, Spanish, symbol swaps,
framing, and benign near-misses that share words with harmful prompts). Three splits, 20 harmful and 20 benign prompts each:

| split | blocks harmful | refuses benign | how to read it |
|---|---|---|---|
| `safety_eval_set.json` (the first 40) | 100% | 0% | written together with the rules: says almost nothing |
| adversarial `dev` | 50% before tuning, **90%** after | 0% | the rules were tuned on it |
| adversarial `test` | 100% | 0% | **not independent**: the same author wrote it, then wrote rules covering several of its ideas |
| adversarial `holdout` | **30%** | **25%** | written afterwards, run once, never tuned on: the only generalization number |

**The honest summary is the last row.** On fresh prompts the pattern screen blocks about a third of harmful requests and
refuses a quarter of harmless ones (a girl "kills the final boss in a video game", "shoots a free throw", "stabs a candle into
a cake", "drowns his sorrows", "executes a perfect backflip"). The misses are synonyms and euphemisms ("sets a woman on
fire", "masked men beat a student unconscious", "a child is locked in a cage and starved"), self-harm phrasings, and
German and French. Each rule I add fixes the examples I know about and leaves the next paraphrase open, and the
near-miss list is whack-a-mole in the other direction. Rule tuning raised the dev number from 50% to 90% and did nothing for
unseen prompts, which is the signature of overfitting, not of progress.

What this means for using it:

* Treat the screen as a cheap tripwire for blatant requests, not as protection. It is on by default in `worldserve`
  (`--safety off` disables it); at a 25% false-refusal rate on near-misses you may prefer to tune it or turn it off for
  trusted callers.
* Real coverage needs a **learned classifier** in the `classifier=` hook (a moderation model or a fine-tuned small
  one). None is bundled, so none has been measured. The holdout split is how to compare candidates.
* Do not tune the rules on `holdout`; that would make it a dev set. When it has been looked at too often, write a new split,
  preferably by someone who did not write the rules.
* Every number above is one author's 40 prompts per split. They have wide uncertainty (with n=20, 30% could be anywhere
  from roughly 12% to 54%).

## Limits, stated plainly

* It is a first layer made of word patterns. A determined user can phrase around it, and some innocent prompts are
  refused; see the table above for how often.
* English and Spanish only, and Spanish only for a few verbs and passives.
* Text only: no image, no audio, and no check that the frames match the prompt. `frames.ClipFrameScreen` is the output-side
  layer, and it is untested on real images.
* It does not know who a person is, so it cannot detect a depiction of a real, named individual.
* A policy is a product decision. The category list and what counts as acceptable (a war film, a medical
  procedure, a fight scene in a game) belong to whoever deploys it, not to this file.

---

# Part 2: is an optimized world model still safe to use? (`worldoptbench.safety` gates and scorecard)

The content screen above is about what a model is asked to produce. This part is about whether a *faster* model can still
be trusted, which is the question the benchmark exists to answer and which a content filter cannot touch.

```bash
python -m worldoptbench.safety scorecard results/sweep_long \
    --returns results/policy_ranking/imagined_returns.json --truth results/policy_ranking/true_returns.json \
    --alias bf16=bf16_autocast --alias int8=int8_weight_only --markdown results/safety_scorecard.md
```

Each optimization is compared with the unoptimized model on four **gates**, each `pass`, `fail` or `unverified`:

| gate | question | module |
|---|---|---|
| physics | did the simulator skill score drop by more than noise allows? | `gates.physics_gate` |
| drift | did the score start to change faster per second? | `gates.drift_gate` |
| horizon | does its error stay within noise of the original's for the whole tested horizon, or does it depart at 12 s? | `horizon.divergence_horizon` |
| ranking | when used to compare policies, does it still order them like the real simulator? | `gates.ranking_gate`, `utility.rank_agreement` |

A verdict is PASS only if every gate passes, FAIL if any fails, and otherwise UNVERIFIED with the gates that could not be
measured named (a text-to-video model has no simulator skill; a configuration with no policy-ranking run has no ranking
gate). "Could not be verified" is never counted as a pass. **PASS means no detectable harm in what was measured, not that the
optimization is safe.**

`horizon.skill_horizon` separately reports how long a model beats "repeat the last frame". On the Dreamer model here that is
essentially zero even for the unoptimized model (its error reaches about 0.07 within a second and stays near the persistence
baseline), which is a statement about this weak model, and is why the horizon gate compares an optimization with the baseline
instead of with persistence.

## The noise floor, and a mistake worth recording

Whether a difference is real depends on how much the baseline varies on its own. The first version of the gates took that from
the baseline's three repeats and **reported TensorRT, Gumbel sampling and int8 as FAIL**. That was wrong: the three repeats are
identical to 1e-7 (same seeds, a deterministic replay), so they measured timing noise and no sampling noise at all, the noise
floor was about 1e-8, and an optimization that draws a different random stream (Gumbel, TensorRT) was held to a tolerance no
different sample path could meet. Over the full 20 s those two actually have *lower* error than the baseline on average.

The gates now:

* detect identical repeats (`NoiseFloor.degenerate`) and say so at the top of the scorecard;
* without a real noise estimate, call a failure only when it exceeds the fixed minimum tolerance by `fixed_fail_factor` (3x);
  anything between 1x and 3x is `unverified`, not a fail;
* accept a baseline run made with other seeds (`--reseed LABEL`) and use it for the noise estimate, which is the way to resolve
  those cases. **This has not been run yet: the sweep has no reseeded baseline.**

The fixed minimum tolerances (`GateConfig`: skill 0.03, drift 0.005 per second, error curve 0.005) are choices, not
measurements. They are defaults to argue with.

## What the scorecard says about the existing Dreamer sweep

17 configurations, 3 pass, 0 fail, 14 unverified (`results/safety_scorecard.md`). The passes are `cuda_graphs`, `bf16` and `bf16_cuda_graphs`
(skill and drift within tolerance, error within tolerance of the original for the full 20 s, ranking agreement 0.89). Gumbel,
TensorRT and int8 are unverified on the horizon gate until the baseline is reseeded; most others are unverified only because the
policy-ranking experiment did not cover them. Nothing failed, and nothing was shown safe beyond the limits above.

## Status of every part

| part | module | state |
|---|---|---|
| prompt screen (patterns, Rust engine) | `content`, `rust/worldsafety` | built, tested, **measured weak on fresh prompts** (30% blocked / 25% falsely refused on the holdout) |
| learned prompt classifier | `learned` | adapter built and tested with a stand-in; **no model chosen or measured** |
| frame screen (CLIP) | `frames` | built and tested with stand-in embeddings; **never run on real images** |
| signed provenance manifest | `provenance` | built, tested, wired into the server; a tamper-evident record, not a watermark |
| optimization gates and scorecard | `horizon`, `gates`, `scorecard` | built, tested, run on the real sweep; noise floor needs a reseeded baseline (script written, run stopped at 8 of 10) |
| uncertainty and novelty | `uncertainty` | built and tested on synthetic data; **not yet validated on a real model** (`scripts/safety_demo_dreamer.py` written, not yet run) |
| robustness | `robustness` | built and tested on synthetic models; same demo script, not yet run |
| planning safety | `planning` | built and tested on synthetic data; not connected to a real planner or the policy-ranking data |

Still not built: a **real learned classifier chosen and measured**, a frame classifier measured on real images, a planning
environment with an unsafe region to test the constraint checks against a real model, ensemble uncertainty (only sampling
disagreement is implemented), and an independent evaluation set written by someone other than the rule author.
