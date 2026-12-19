# World-model safety: what is supported and what is not (one page)

Plain words. Every number is in `SAFETY.md` with its sample size and limits; this page only says what to believe.

## What the evidence supports
* **Gates for optimizations work.** On two trained walker models the destructive positive controls fail the gates and six real optimizations pass.
* **Poisoning is a real risk and a data screen helps.** A tenth of a real Dreamer world model's training episodes was enough to plant a backdoor (52% of triggered rollouts darkened) with no change in ordinary error. On the toy model, 1% poisoning was enough. A brightness-jump screen and a pixel-jump screen between them catch every attack tried except that a small colour tint slips past the pixel screen; the model-level trigger scan finds the large backdoors without being told the trigger, and misses the tint.
* **Corrupted memory can be detected, at a price.** A conformal threshold brings the false alarms to 2% to 7%. Noise in the state is caught immediately. A swapped (wrong but plausible) memory is mostly missed: at best about a third are caught.
* **Imagined futures are trustworthy only briefly.** The disagreement between imagination seeds gives a calibrated horizon about a third longer than a fixed cut-off, but without any limit most 3-second rollouts exceed the error tolerance.
* **Model collapse is visible in sharpness, not error.** The toy collapse run kept its held-out error flat while rollouts blurred; a sharpness test flagged every seed from the first generation.

## What is only partly supported
* The pixel watermark (Video Seal) survives ordinary edits but not a determined attacker: re-drawing the clip with a diffusion model, or a query-only attack with a few hundred to a thousand queries, removes it in most cases. Treat it as good-faith provenance.
* The learned prompt classifier blocks all of the unsafe test prompts but wrongly refuses many safe near-misses; a human review band reduces that, with no reviewer measured.
* Uncertainty from sampling disagreement correlates only moderately with error (rank correlation 0.3 to 0.5) and is weaker between independently trained models.

## What does not work or was not shown
* The output screen misses graphic violence on the SafeSora test clips (42% caught). Needs a better screen; the stronger dataset (SafeWatch-Bench) needs the user's own access.
* The zero-shot CLIP frame screen is unusable on this stylised footage.
* The planning study did not show that the model foresees reward collapses better than "nothing changes".
* Not built: a quarantine buffer for new training data, a shadow or canary release stage, collapse tests on a real Dreamer model across generations, planning metrics for paired candidates.

## Caveats on everything
Most tests use one small walker model, a handful of seeds, and toy models; several choices (which screen to run on which attack) were made after seeing results and are marked as such in `SAFETY.md`. The survey comparison (`SAFETY.md`, "What more of the survey asks for") is second-hand. None of this is a certification of any model.
