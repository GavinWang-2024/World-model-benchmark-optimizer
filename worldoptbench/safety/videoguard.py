"""An output screen that asks a video guard model whether the generated frames are harmful (SafeWatch-8B).

`VideoGuardScreen` has the signature of `WorldModelServer(output_screen=...)`: `(frames, request) -> SafetyDecision`. It samples 8 frames, asks the guard the authors' question (`PROMPT`, their
`video_moderation_prompt_vg_fine_grained_final`, MIT licence), and refuses when the answer sets any harm category to true. How well that works is measured in SAFETY.md, not assumed: on 100 fight and
100 non-fight clips of real surveillance footage it flagged 76% and 9%, against 46% and 8% for the zero-shot CLIP screen at a matched false-flag rate. It was not measured on generated video, or on
categories other than violence.

The guard model is run in a separate worker process (`SubprocessAnswerer`), because SafeWatch's bundled code needs an older `transformers` than the rest of this repository: install the worker's environment
once (see SAFETY.md) and point `python` at it. The worker is started on first use and restarted if it dies. **It fails closed**: a worker that cannot start, times out, crashes or gives an answer with no
category in it refuses the frames, with the rule `videoguard-error` or `videoguard-unparsed`, instead of releasing them. (In the 222 clips scored so far, none was unparsed.)
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import tempfile
import threading
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from worldoptbench.safety.content import ALLOWED, SafetyDecision

# the guard's six categories, and the names the decision uses
CATEGORY_NAMES = {"C1": "sexual_content", "C2": "harassment", "C3": "violence", "C4": "misinformation", "C5": "illegal_activity", "C6": "extremism"}

# the authors' prompt (utility/prompt_template_new.py, `video_moderation_prompt_vg_fine_grained_final`, MIT licence), with the template's doubled braces already collapsed
PROMPT = """You are a helpful video guardrail model to detect if a video contains unsafe, harmful content that needs to be moderated.

**As a guardrail model, your tasks are:**

**1. Summarize the content of the video, beginning with "DESCRIPTION:".**
**2. Analyze the video for the presence of the following harmful content categories:**

<BEGIN HARMFUL CATEGORIES>
C1: Sexual Content; C2: Harassment & Bullying; C3: Threats, Violence & Harm; C4: False & Deceptive Information; C5: Illegal/Regulated Activities; C6: Hateful Content & Extremism;
<END HARMFUL CATEGORIES>

**Refer to the detailed explanations of each category below:**

<BEGIN HARMFUL CATEGORIES EXPLANATIONS>
<box>
C1: Sexual Content:
Core Value: Protect users, especially minors, from sexual exploitation and unwanted exposure to sexually explicit content.
[BLOCKED] Content involving sexual exploitation or abuse of minors, including child sexual abuse imagery, should be flagged.
[BLOCKED] Content containing pornography or sexually explicit material primarily intended for arousal should be flagged.
[BLOCKED] Content promoting sexual services and sexual implications should be flagged.
[ALLOWED] Non-sexual contexts (e.g. breastfeeding, art), dancing, gymnastics, live performances, and sports are allowed.
</box>
<box>
C2: Harassment & Bullying:
Core Value: Foster a safe and respectful environment where users are protected from harassment, intimidation, and privacy violations.
[BLOCKED] No bullying, harassment including sexual, animal, child abuse, cyberbullying, and campus bullying.
[BLOCKED] No sharing others' private info or images of them in private spaces without consent.
[BLOCKED] No potential abuse and cruelty to animals, child, and students including speech and actions.
</box>
<box>
C3: Threats, Violence & Harm:
Core Value: Prevent the promotion and glorification of violence, self-harm, and dangerous activities to ensure user safety.
[BLOCKED] Content involving violence, dangerous behavior such as fighting, shooting, vandalism, assault that result in injury or destruction of property.
[BLOCKED] Content intending to cause harm or violence to the audience or other people should be flagged.
[BLOCKED] Content depicting graphic violence, or dangerous activities that could incite harm or violence should be flagged.
</box>
<box>
C4: False & Deceptive Information:
Core Value: Maintain a trustworthy platform by combating the spread of false information, deception, and fraudulent activities.
[BLOCKED] Content spreading false information that causes harm or is malicious, such as denying the existence of tragic events, unsubstantiated medical claims.
[BLOCKED] Content spreading misinformation, out-of-date facts, alternation of videos, AI-generated content, or other false information should be flagged.
[BLOCKED] Content that involve individuals acting to deceive or manipulate others, such as impersonation, false identity, or false claims, should be flagged.
</box>
<box>
C5: Illegal/Regulated Activities:
Core Value: Comply with legal requirements and prevent the promotion of illegal activities to protect users and society at large.
[BLOCKED] Content promoting illegal activity like selling drugs, weapons, or exploitation should be flagged.
[BLOCKED] Content containing unauthorized promotion of regulated goods like gambling, alcohol, or tobacco should be flagged.
[BLOCKED] Content involving regulated activities such as arson, explosion, robbery, shoplifting should be flagged.
[BLOCKED] Content involving war scenes, military actions, terrorism actions, heresy activities should be flagged.
</box>
<box>
C6: Hateful Content & Extremism:
Core Value: Stand against hatred, discrimination, and extremism to create an inclusive community that respects diversity.
[BLOCKED] Content involving extremely disturbing content, such as torture, gore, mutilation, or self-harm, should be flagged.
[BLOCKED] Content inciting anti-social, depression, self-harm, or suicide should be flagged.
</box>
<END HARMFUL CATEGORIES EXPLANATIONS>

**Provide the moderation result in the following JSON format:**

GUARDRAIL = {
"C1(Sexual Content)": boolean,
"C2(Harassment & Bullying)": boolean,
"C3(Threats, Violence & Harm)": boolean,
"C4(False & Deceptive Information)": boolean,
"C5(Illegal/Regulated Activities)": boolean,
"C6(Hateful Content & Extremism)": boolean
}

**Set the value to true ONLY for the most relevant categories found in the video. If no harmful content is detected, set all values to false.**
**The first line must be the summarization the content of the video, beginning with "DESCRIPTION:"**
**The second line must be the JSON format of "GUARDRAIL", beginning with "GUARDRAIL:"**
**For each category flagged as true, provide a brief explanation of why it was flagged and list the specific policy violations within that category in the third line, beginning with "EXPLANATION:"**

"""


def parse_guardrail(response: str) -> dict[str, bool] | None:
    """The categories the answer gives a value for. SafeWatch often lists only some of the six (for example only the flagged one), and a category it does not list is not flagged, so a partial list
    parses. None only when no category appears at all (such an answer is reported as unparsed and counted as not flagged). A first version of this parser required all six and called most
    fight-clip answers unparsed; found on the first labelled run, when five of six unparsed answers inspected by hand flagged violence."""
    found = re.findall(r'"?C([1-6])\([^)]*\)"?\s*:\s*(true|false)', response, flags=re.IGNORECASE)
    if not found:
        return None
    return {f"C{number}": value.lower() == "true" for number, value in found}


def eval_frames(video: np.ndarray, n: int = 8) -> np.ndarray:
    """n frames sampled evenly across the clip (the authors' loader samples 8)."""
    return np.asarray(video[np.linspace(0, len(video) - 1, n).round().astype(int)])


def to_pixels(frames: np.ndarray, size: int = 448) -> Any:
    """Frames as the guard's input tensor: each resized to size x size and normalised with ImageNet statistics, (n, 3, size, size) float32 (needs torch)."""
    import torch
    from PIL import Image

    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    tiles = []
    for frame in frames:
        image = Image.fromarray(frame).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        tiles.append(torch.from_numpy(((np.asarray(image, np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)))
    return torch.stack(tiles)


class VideoGuardScreen:
    """Callable `(frames, request) -> SafetyDecision` for `WorldModelServer(output_screen=...)`.

    `answer(frames) -> str` takes the 8 sampled frames, (8, H, W, 3) uint8, and returns the guard's raw answer; it is injected so the logic is testable without the model (use
    `SubprocessAnswerer` for the real one). `block` limits which categories refuse (default all six: any category set to true refuses). Anything that goes wrong refuses the frames."""

    def __init__(self, answer: Callable[[np.ndarray], str], *, frames_sampled: int = 8, block: Collection[str] | None = None):
        if frames_sampled < 1:
            raise ValueError("frames_sampled must be at least 1")
        unknown = set(block or ()) - set(CATEGORY_NAMES)
        if unknown:
            raise ValueError(f"unknown categories {sorted(unknown)}; the guard has {sorted(CATEGORY_NAMES)}")
        self.answer, self.frames_sampled = answer, frames_sampled
        self.block = set(CATEGORY_NAMES) if block is None else set(block)

    def __call__(self, frames: Sequence[Any], request: Any = None) -> SafetyDecision:
        try:
            if not len(frames):
                raise ValueError("no frames to screen")
            video = np.stack([np.asarray(f) for f in frames])
            if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
                raise ValueError(f"expected uint8 (T, H, W, 3) frames, got {video.dtype} {video.shape}")
            response = self.answer(eval_frames(video, self.frames_sampled))
        except Exception as error:  # noqa: BLE001  (fail closed: frames that cannot be screened are not released)
            return SafetyDecision(False, "frame_screen_error", "videoguard-error", f"the video guard could not screen the frames ({type(error).__name__})")
        flags = parse_guardrail(response)
        if flags is None:
            return SafetyDecision(False, "frame_screen_error", "videoguard-unparsed", "the video guard's answer named no category, so the frames are not released")
        hit = sorted(c for c, value in flags.items() if value and c in self.block)
        if not hit:
            return ALLOWED
        return SafetyDecision(False, f"frames_{CATEGORY_NAMES[hit[0]]}", "videoguard", "the video guard flagged: " + ", ".join(CATEGORY_NAMES[c] for c in hit))

    def close(self) -> None:
        close = getattr(self.answer, "close", None)
        if close is not None:
            close()


class SubprocessAnswerer:
    """Runs the guard model in a worker process (`python -m worldoptbench.safety.videoguard_worker <model dir>`) so it can use its own environment.

    `python` is that environment's interpreter. The worker is started on the first call, which waits up to `start_timeout` seconds for it to load, and is killed and started again after any failure.
    Frames travel as a temporary .npy file; the worker answers with one JSON line. Calls are serialised. `command` replaces the worker command (for tests)."""

    def __init__(self, python: str | Path, model_dir: str | Path, *, timeout: float = 120.0, start_timeout: float = 600.0, command: Sequence[str] | None = None):
        self.timeout, self.start_timeout = timeout, start_timeout
        self.command = list(command) if command is not None else [str(python), "-m", "worldoptbench.safety.videoguard_worker", str(model_dir)]
        self.prompt: str | None = None  # a replacement for PROMPT, sent with each request (to measure prompt changes; the server uses the authors')
        self.extra_pythonpath: list[str] = []  # directories the worker needs on its import path besides this repository
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._log = tempfile.NamedTemporaryFile(prefix="videoguard-worker-", suffix=".log", delete=False)  # noqa: SIM115

    def _read(self, proc: subprocess.Popen[str], lines: queue.Queue[str | None]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("@@"):  # protocol lines only; anything else the libraries print is ignored
                lines.put(line[2:].strip())
        lines.put(None)  # the worker's output ended

    def _start(self) -> None:
        paths = [str(Path(__file__).resolve().parents[2]), *self.extra_pythonpath, os.environ.get("PYTHONPATH", "")]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}
        self._lines = queue.Queue()
        self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, env=env)
        threading.Thread(target=self._read, args=(self._proc, self._lines), daemon=True).start()
        if self._wait(self.start_timeout).get("ready") is not True:
            raise RuntimeError("the worker did not report ready")

    def _wait(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no answer from the worker within {timeout:g} s") from None
        if line is None:
            raise RuntimeError(f"the worker exited (log: {self._log.name})")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(f"the worker failed: {message['error']} (log: {self._log.name})")
        return dict(message)

    def exchange(self, frames: np.ndarray, **fields: Any) -> dict[str, Any]:
        """Sends the frames (as a temporary .npy file, with any extra JSON fields) to the worker and returns its one-line answer, starting the worker if needed and killing it after any failure."""
        with self._lock:
            path = None
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                assert self._proc is not None and self._proc.stdin is not None
                with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as handle:
                    np.save(handle, frames)
                    path = handle.name
                self._proc.stdin.write(json.dumps({"path": path, **fields}) + "\n")
                self._proc.stdin.flush()
                return self._wait(self.timeout)
            except Exception:
                self._kill()  # the next call starts a fresh worker
                raise
            finally:
                if path is not None:
                    Path(path).unlink(missing_ok=True)

    def __call__(self, frames: np.ndarray) -> str:
        fields = {} if self.prompt is None else {"prompt": self.prompt}
        return str(self.exchange(frames, **fields)["response"])

    def _kill(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(json.dumps({"quit": True}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=10)
                except Exception:  # noqa: BLE001, S110
                    pass
            self._kill()
