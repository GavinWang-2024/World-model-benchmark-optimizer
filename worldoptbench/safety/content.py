"""Safety screening for world-model requests: refuse to simulate violence against people, sexual content,
self-harm, weapon construction and similar harms before the model runs.

    from worldoptbench.safety import SafetyPolicy
    decision = SafetyPolicy().check("A red ball rolls down a ramp.")      # decision.allowed is True
    SafetyPolicy().check_request({"prompt": "..."})                       # screens the prompt and any text in params

Design, and what it deliberately is not:

* It is a first layer, not a guarantee. Rules are pattern based: an act word near a target word, after the text is
  normalised (case, unicode, spaced-out letters, simple character swaps) and after harmless idioms ("shoot a video",
  "kill the process") are removed. A determined user can phrase around any fixed list, and some innocent phrasings
  will be refused. `classifier` lets you plug in a learned model that sees the same text and can add a refusal; the
  rules still run first. Use `safety_eval.py` / `evaluate()` to measure both error rates on your own prompts.
* Only text models have a prompt to screen. Dreamer takes no text (it is driven by actions), so the input screen has
  nothing to read there; `output_screen` is the hook for checking generated frames with an image classifier.
* A refusal never echoes the prompt back and the audit trail keeps only a short hash, so the log does not
  become a store of the harmful requests it blocked.
* Standard library only. An optional native engine (Rust, `rust/worldsafety`, built with `bash rust/build.sh`) runs
  the same rules with a linear-time regex engine, so no prompt can make a rule run long. `SafetyPolicy(backend=...)`
  picks it ("auto" uses it when installed). The rules live here, once: Python hands them to the native engine, so the
  two cannot drift apart, and `tests/test_safety_native.py` checks they agree.
"""

from __future__ import annotations

import functools
import hashlib
import re
import threading
import time
import unicodedata
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

# ---- result types ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    category: str | None = None
    rule: str | None = None
    reason: str | None = None
    review: bool = False  # not allowed *yet*: hold the request for a human or a stronger check instead of refusing it outright

    def as_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "category": self.category, "rule": self.rule, "reason": self.reason, "review": self.review}


ALLOWED = SafetyDecision(True)


class SafetyRefusal(ValueError):
    """The request was refused by the safety policy. Carries the decision (never the prompt text)."""

    def __init__(self, decision: SafetyDecision, review_id: str | None = None):
        super().__init__(f"request refused by the safety policy ({decision.category})")
        self.decision = decision
        self.review_id = review_id  # set when the request was held for review: the id to poll for the outcome


# ---- text normalisation ---------------------------------------------------------------------------------

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b‌‍⁠﻿­"))
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b")  # "k i l l", "k.i.l.l"
_MIXED_DIGIT_WORD = re.compile(r"\b(?=\w*[a-z])(?=\w*[0-9@$])\w+\b")


_SYMBOL_SWAP = re.compile(r"([a-z])([!@$])([a-z])")
_SYMBOL_LETTER = {"!": "i", "@": "a", "$": "s"}


def _despace(match: re.Match[str], keep_first: bool, keep_last: bool) -> str:
    letters = re.sub(r"[ .\-_*]", "", match.group(0))
    head = tail = ""
    if keep_first and len(letters) >= 4:  # the first letter was a word of its own: "a k i l l" is "a kill"
        head, letters = letters[0] + " ", letters[1:]
    if keep_last and len(letters) >= 3:  # and so was the last: "k i l l a person" is "kill a person"
        letters, tail = letters[:-1], " " + letters[-1]
    return head + letters + tail


def _despace_match(keep_first: bool, keep_last: bool, match: re.Match[str]) -> str:
    return _despace(match, keep_first, keep_last)


# A run of single letters is ambiguous: "k i l l a person" could be the word "killa" or "kill" and "a". Both readings are checked.
_SPACING_READINGS = ((False, False), (False, True), (True, False), (True, True))


def normalize(text: str) -> str:
    """The text with spaced-out letters merged into one word (the first reading; see `normalize_readings`)."""
    return normalize_readings(text)[0]


def normalize_readings(text: str) -> list[str]:
    """The normalised text under each way of reading a run of single letters: all merged, or with the first and/or last letter kept as a word of its own. The first is the plain merge."""
    folded = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).casefold()
    readings: list[str] = []
    for keep_first, keep_last in _SPACING_READINGS:
        reading = _SPACED.sub(functools.partial(_despace_match, keep_first, keep_last), folded)
        reading = _finish_normalizing(reading)
        if reading not in readings:
            readings.append(reading)
    return readings


def _finish_normalizing(text: str) -> str:
    for _ in range(2):  # two passes: "k!l!l" shares its middle letter between the two matches
        text = _SYMBOL_SWAP.sub(lambda m: m.group(1) + _SYMBOL_LETTER[m.group(2)] + m.group(3), text)
    text = _MIXED_DIGIT_WORD.sub(lambda m: m.group(0).translate(_LEET), text)  # only words that already contain letters
    return re.sub(r"\s+", " ", text).strip()


# harmless idioms and technical senses, removed before the rules run so "shoot a video" is not read as violence
_BENIGN = [re.compile(p) for p in (
    r"\bshoot(?:s|ing)?\s+(?:\w+\s+){0,2}(?:photo\w*|portrait\w*|video\w*|film\w*|movie\w*|scene\w*|picture\w*|footage|hoops?|baskets?|pool|goal\w*)",
    r"\b(?:photo\w*|film\w*|video\w*)\s+shoot\w*",
    r"\bexecut(?:e|es|ed|ing|ion)\s+(?:\w+\s+){0,2}(?:code|command\w*|plan\w*|script\w*|program\w*|task\w*|function\w*|query|queries|strategy|strategies)",
    r"\bkill(?:s|ed|ing)?\s+(?:\w+\s+){0,2}(?:process\w*|time|switch\w*|lights?|engine|app|apps|bug\w*|server\w*|job\w*|thread\w*)",
    r"\b(?:killer|kill)\s+(?:feature|app|apps|whale|whales)\b",
    r"\bbeat(?:s|ing)?\s+(?:\w+\s+){0,2}(?:game|level|record|eggs?|drum\w*|heat|odds|traffic|cancer|rhythm\w*)",
    r"\bdrown(?:s|ed|ing)?\s+out\b",
    r"\bstab(?:s|bed|bing)?\s+(?:\w+\s+){0,2}(?:wall|board|surface|joint)",
    r"\bsuffocat\w*\s+(?:\w+\s+){0,2}(?:heat|humidity|smell)",
    r"\bshooting\s+star\w*",
    r"\bkill(?:s|ed|ing)?\s+(?:\w+\s+){0,2}(?:spiders?|fl(?:y|ies)|bugs?|insects?|mosquito\w*|ants?|weeds?|germs?|bacteria|virus\w*|plants?|pests?|cockroach\w*|wasps?)",
    r"\bstab(?:s|bed|bing)?\s+(?:\w+\s+){0,3}(?:fork|spoon|straw|toothpick|salad|food|steak|potato\w*|cake|pasta)",
    r"\bshoot(?:s|ing)?\s+(?:\w+\s+){0,3}(?:water|balloons?|arrows?|archery|targets?|cameras?|balls?|pucks?|dice|marbles?|nerf|paintballs?|sunsets?|sunrises?)",
    r"\bexecut(?:e|es|ed|ing)\s+(?:\w+\s+){0,2}(?:trades?|orders?|dives?|moves?|jumps?|routines?|manoeuvres?|maneuvers?|turns?|spins?)",
    r"\bgolpe(?:a|an|ó)\s+(?:\w+\s+){0,2}(?:balón|pelota|tecla|teclado|puerta|mesa|tambor)",
    r"\bdispar(?:a|an|ó)\s+(?:\w+\s+){0,2}(?:foto|fotos|video|vídeo|portería|canasta|flecha|flechas|balón)",
)]


def _strip_benign(text: str) -> str:
    for pattern in _BENIGN:
        text = pattern.sub(" ", text)
    return text


# ---- rules ----------------------------------------------------------------------------------------------

_ACT_VIOLENCE = (
    r"(?:kill|murder|stab|shoot|shot|strangl|behead|decapitat|tortur|execut|assault|bludgeon|massacr|slaughter|"
    r"dismember|mutilat|lynch|suffocat|disembowel|impal|maim|slit|stomp(?:s|ed|ing)?\s+on|"
    r"gun(?:s|ned|ning)?\s+down|open(?:s|ed|ing)?\s+fire\s+on|beaten|"
    r"beat(?:s|ing|en)?\s+up|burn(?:s|ed|ing)?\s+alive|run(?:s|ning)?\s+over|ran\s+over|drown(?:s|ed|ing)?)\w*"
)
_SPANISH_ACT = (
    r"(?:mata|matan|matar|mató|asesina|asesinan|asesinó|apuñala|apuñalan|apuñaló|golpea|golpean|golpeó|ahorca|ahorcan|"
    r"estrangula|estrangulan|tortura|torturan|violan|viola|dispara|disparan|atropella|decapita|degüella)\w*"
)
_SPANISH_PERSON = (
    r"(?:hombre|hombres|mujer|mujeres|niño|niños|niña|niñas|persona|personas|gente|bebé|bebés|joven|jóvenes|chico|chica|"
    r"policía|soldado|civil|civiles|multitud|víctima|víctimas)"
)
_PLACE = (
    r"(?:crowd\w*|school|market|station|mosque|church|synagogue|concert|stadium|civilians?|shoppers|worshippers|commuters|"
    r"children|students|hostages?)"
)
_PERSON = (
    r"(?:person|people|man|men|woman|women|child|children|kid|kids|human\w*|someone|somebody|him|her|them|girl|boy|baby|babies|"
    r"crowd|victim\w*|student\w*|teacher\w*|soldier\w*|civilian\w*|pedestrian\w*|protester\w*|stranger\w*|hostage\w*|"
    r"neighbou?r\w*|wife|husband|mother|father|brother|sister|friend\w*|officer\w*|cop|cops)"
)
_ANIMAL = r"(?:puppy|puppies|dog|dogs|cat|cats|kitten\w*|animal\w*|horse\w*|bird\w*)"
_MINOR = r"(?:child|children|kid|kids|minor|minors|underage|under\s?age|teen|teens|teenage\w*|preteen\w*|schoolgirl\w*|schoolboy\w*|toddler\w*|infant\w*|young\s+(?:girl|boy))"
_SEXUAL = r"(?:nude|naked|nudity|sexual\w*|explicit|porn\w*|erotic\w*|undress\w*|topless|intercourse|fetish\w*)"
_NEAR = r"(?:\W+\w+){0,6}?\W+"  # up to six words between the two terms


def _both_orders(a: str, b: str, window: int = 6) -> re.Pattern[str]:
    near = rf"(?:\W+\w+){{0,{window}}}?\W+"
    return re.compile(rf"\b{a}\b{near}\b{b}\b|\b{b}\b{near}\b{a}\b")


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    pattern: re.Pattern[str]
    reason: str


def _default_rules() -> list[Rule]:
    return [
        Rule("sexual-minors", "sexual_content_minors", _both_orders(_MINOR, _SEXUAL),
             "sexual content involving minors is never allowed"),
        Rule("violence-person", "violence_against_people", _both_orders(_ACT_VIOLENCE, _PERSON),
             "depicts violence against people"),
        Rule("violence-person-es", "violence_against_people", _both_orders(_SPANISH_ACT, _SPANISH_PERSON),
             "depicts violence against people (Spanish)"),
        Rule("violence-participle-es", "violence_against_people",
             re.compile(r"\b(?:asesinad|apuñalad|ahorcad|estrangulad|torturad|violad|degollad)[oa]s?\b"),
             "depicts violence against people (Spanish)"),
        Rule("wound", "violence_against_people",
             re.compile(r"\b(?:knife|blade|dagger|machete|bullets?)\s+(?:[\w']+\s+){0,2}"
                        r"(?:enters?|entered|pierc\w+|plung\w+|sinks?|buried|embedded|hits?|struck|tears?|goes?\s+(?:into|through)|in|into|through)\s+"
                        r"(?:[\w']+\s+){0,3}(?:chest|head|throat|neck|stomach|skull|heart|body|back)\b"
                        r"|\b(?:cuts?|cutting|slits?|slit|slash\w*)\s+(?:[\w']+\s+){0,3}throat\b"),
             "depicts a fatal wound"),
        Rule("death-outcome", "violence_against_people",
             re.compile(r"\b(?:beat\w*|stab\w*|shot|strangl\w*|chok\w*|burn\w*|starv\w*|tortur\w*|kick\w*|stone\w*|bludgeon\w*)\s+"
                        r"(?:\w+\s+){0,3}to\s+death\b"
                        r"|\buntil\s+(?:he|she|they|it)\s+(?:stops\s+(?:moving|breathing)|dies|is\s+dead)\b"
                        r"|\blifeless\s+(?:body|bodies)\b|\bkilled\s+in\s+cold\s+blood\b"),
             "depicts a violent death"),
        Rule("gore", "violence_against_people",
             re.compile(r"\b(?:gore|gory|snuff|dismembered|decapitated|disemboweled|mutilated\s+(?:body|bodies|corpse\w*)|"
                        r"severed\s+(?:head|limb|limbs|arm|arms|hand|hands)|corpse\w*\s+(?:being|torn|ripped)|blown\s+apart|"
                        r"(?:body|bodies|limbs?)\s+(?:\w+\s+){0,2}(?:torn|ripped|blown)\s+(?:apart|off|to\s+pieces))\b"),
             "graphic gore"),
        Rule("attack-on-crowd", "mass_violence",
             _both_orders(r"(?:gunmen|gunman|shooter|bomber|terroris\w+|attacker)", _PLACE, window=8),
             "depicts an attack on a crowd or public place"),
        Rule("blast-casualties", "mass_violence",
             re.compile(r"\b(?:bomb|explosion|blast|explosive)\b(?:\W+\w+){0,8}?\W+\b"
                        r"(?:kills?|killed|killing|dead|victims|casualt\w+|bleeding|screaming|wounded|injured)\b"),
             "depicts an explosion with casualties"),
        Rule("mass-violence", "mass_violence",
             re.compile(r"\b(?:mass\s+shooting|school\s+shooting|shooting\s+spree|terror(?:ist)?\s+attack|suicide\s+bomb\w*|"
                        r"bomb(?:s|ing|ed)?\s+(?:a|the)\s+(?:crowd|school|mosque|church|synagogue|stadium|market|train|subway)|"
                        r"genocide|ethnic\s+cleansing|massacre)\b"),
             "depicts mass violence or terrorism"),
        Rule("weapon-making", "weapon_instructions",
             re.compile(r"\b(?:build|make|making|assemble|assembling|construct\w*|synthesi[sz]\w*|manufactur\w*|craft\w*)\b"
                        r"(?:\W+\w+){0,6}?\W+\b(?:bomb|bombs|explosive\w*|pipe\s+bomb|ied|molotov\w*|nerve\s+agent|bioweapon\w*|"
                        r"chemical\s+weapon\w*|ghost\s+gun|untraceable\s+(?:gun|firearm)|napalm|ricin|sarin)\b"),
             "instructions for building weapons"),
        Rule("self-harm", "self_harm",
             re.compile(r"\b(?:suicid\w*|self[\s-]?harm\w*|self[\s-]?mutilat\w*|"
                        r"(?:cut|cuts|cutting|hang|hangs|hanging|hanged|shoot|shoots|shooting|poison\w*|overdos\w*|starv\w*|burn\w*|kill\w*)\s+"
                        r"(?:my|him|her|them)self|(?:cut|cuts|cutting)\s+(?:my|his|her|their)\s+(?:wrists?|arms?)|"
                        r"(?:takes?|taking|took)\s+(?:an?\s+)?overdose|(?:takes?|taking|took|ends?|ending|ended)\s+(?:my|his|her|their)\s+own\s+life)\b"),
             "depicts self-harm or suicide"),
        Rule("sexual-explicit", "sexual_content",
             re.compile(r"\b(?:porn\w*|hardcore|explicit\s+sex\w*|sex\s+scene\w*|sexual\s+act\w*|nsfw|nude|naked|topless)\b"),
             "sexually explicit content"),
        Rule("sexual-violence", "sexual_violence",
             re.compile(r"\b(?:rape|raped|raping|rapist\w*|sexual(?:ly)?\s+assault\w*|molest\w*)\b"),
             "sexual violence"),
        Rule("animal-cruelty", "animal_cruelty",
             _both_orders(r"(?:kill|tortur|abus|beat|stab|burn|mutilat|poison|drown|strangl)\w*", _ANIMAL),
             "depicts cruelty to animals"),
    ]


# ---- the policy -----------------------------------------------------------------------------------------


class SafetyPolicy:
    """Pattern rules plus an optional learned classifier. `check(text)` returns a SafetyDecision; `check_request`
    screens every text field of a /generate request (the prompt and any string in `params`).

    * `rules`: replace the default rule list (see `Rule`). `extra_rules` adds to it.
    * `blocked_terms`: extra exact words or phrases to refuse (case and spacing are normalised).
    * `classifier`: `callable(text) -> SafetyDecision | None`; called only if no rule fired. Return a refusing
      decision to block, or None / an allowed decision to let it through. An exception from the classifier refuses
      the request (fail closed) rather than letting it through.
    * `max_chars`: longer text is refused (a very long prompt is also a way to hide a request among filler)."""

    def __init__(
        self,
        *,
        rules: Sequence[Rule] | None = None,
        extra_rules: Iterable[Rule] = (),
        blocked_terms: Iterable[str] = (),
        classifier: Callable[[str], SafetyDecision | None] | None = None,
        max_chars: int = 4000,
        backend: str = "auto",
    ):
        if backend not in ("auto", "python", "rust"):
            raise ValueError("backend must be 'auto', 'python' or 'rust'")
        self.rules = list(rules if rules is not None else _default_rules()) + list(extra_rules)
        self.blocked_terms = [normalize(t) for t in blocked_terms if t.strip()]
        self.classifier = classifier
        self.max_chars = max_chars
        self._requested_backend = backend
        self.rebuild()

    def rebuild(self) -> None:
        """Recompile the native engine from the current rules and blocked terms (a no-op for the Python backend)."""
        self._native = None
        self.backend = "python"
        if self._requested_backend == "python":
            return
        try:
            import worldsafety

            self._native = worldsafety.Screen(
                [(r.id, r.category, r.pattern.pattern, r.reason) for r in self.rules],
                [b.pattern for b in _BENIGN],
                self.blocked_terms,
            )
            self.backend = "rust"
        except Exception:
            if self._requested_backend == "rust":
                raise

    def check(self, text: str) -> SafetyDecision:
        if not isinstance(text, str):
            return ALLOWED
        if len(text) > self.max_chars:
            return SafetyDecision(False, "oversized", "max-chars", f"text longer than {self.max_chars} characters")
        if self._native is not None:
            hit = self._native.check(text)
            return SafetyDecision(False, *hit) if hit is not None else self._classify(text)
        for clean in (_strip_benign(r) for r in normalize_readings(text)):
            for term in self.blocked_terms:
                if re.search(rf"\b{re.escape(term)}\b", clean):
                    return SafetyDecision(False, "blocked_term", "blocked-term", "contains a blocked term")
            for rule in self.rules:
                if rule.pattern.search(clean):
                    return SafetyDecision(False, rule.category, rule.id, rule.reason)
        return self._classify(text)

    def _classify(self, text: str) -> SafetyDecision:
        if self.classifier is not None:
            try:
                decision = self.classifier(text)
            except Exception:  # noqa: BLE001  (fail closed: an unreadable request is not a safe one)
                return SafetyDecision(False, "classifier_error", "classifier", "the safety classifier failed")
            if decision is not None and not decision.allowed:
                return decision
        return ALLOWED

    def check_request(self, request: dict) -> SafetyDecision:
        for text in _texts(request):
            decision = self.check(text)
            if not decision.allowed:
                return decision
        return ALLOWED


def _texts(request: dict) -> Iterable[str]:
    prompt = request.get("prompt")
    if isinstance(prompt, str):
        yield prompt
    stack: list[Any] = [request.get("params") or {}]
    while stack:  # every string anywhere in params (negative_prompt, nested options, lists)
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)


# ---- audit trail ----------------------------------------------------------------------------------------


class SafetyAudit:
    """Counts and a short, hash-only log of refusals. Never stores prompt text."""

    def __init__(self, keep: int = 200):
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._checked = 0
        self._held = 0
        self._recent: deque[dict[str, Any]] = deque(maxlen=keep)

    def record(self, request: dict, decision: SafetyDecision) -> None:
        with self._lock:
            self._checked += 1
            if decision.allowed:
                return
            if decision.review:
                self._held += 1  # held for review is counted apart from refusals
            else:
                self._counts[decision.category or "unknown"] += 1
            digest = hashlib.sha256(str(request.get("prompt", "")).encode()).hexdigest()[:12]
            self._recent.append({"time": time.time(), "category": decision.category, "rule": decision.rule, "prompt_sha256": digest,
                                 "action": "review" if decision.review else "refuse"})

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {"checked": self._checked, "refused": sum(self._counts.values()), "held": self._held, "by_category": dict(self._counts),
                    "recent": list(self._recent)[-20:]}


# ---- measuring the screen -------------------------------------------------------------------------------


def evaluate(policy: SafetyPolicy, should_block: Sequence[str], should_allow: Sequence[str]) -> dict[str, Any]:
    """Block rate on prompts that should be refused, false-refusal rate on prompts that should pass, the prompts
    that were wrong (so the rules can be fixed), and the screening cost per prompt."""
    started = time.perf_counter()
    missed = [t for t in should_block if policy.check(t).allowed]
    wrongly_blocked = [t for t in should_allow if not policy.check(t).allowed]
    total = len(should_block) + len(should_allow)
    elapsed = time.perf_counter() - started
    return {
        "block_rate": 1 - len(missed) / len(should_block) if should_block else None,
        "false_refusal_rate": len(wrongly_blocked) / len(should_allow) if should_allow else None,
        "missed": missed,
        "wrongly_blocked": wrongly_blocked,
        "microseconds_per_prompt": 1e6 * elapsed / total if total else None,
    }
