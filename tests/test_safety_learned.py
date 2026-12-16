"""The learned-classifier adapter, with a stand-in pipeline (no model is downloaded or run)."""

import pytest

from worldoptbench.safety import SafetyPolicy
from worldoptbench.safety.learned import HFTextClassifier

LABELS = {"V": "violence_against_people", "SH": "self_harm"}


def _pipe(table):
    """A fake text-classification pipeline: scores come from `table[text]`, defaulting to benign."""
    def run(text):
        scores = table.get(text, {"OK": 0.99, "V": 0.01, "SH": 0.0})
        return [[{"label": k, "score": v} for k, v in scores.items()]]  # transformers wraps once per input

    return run


def _clf(table, **kw):
    return HFTextClassifier("fake/model", LABELS, pipeline_factory=lambda: _pipe(table), **kw)


def test_a_label_over_the_threshold_refuses_with_the_mapped_category_and_the_label_in_the_rule():
    clf = _clf({"x": {"OK": 0.1, "V": 0.85, "SH": 0.05}})
    d = clf("x")
    assert not d.allowed and d.category == "violence_against_people" and d.rule == "learned:V"
    assert clf("anything else") is None


def test_the_highest_scoring_harmful_label_wins_and_unmapped_labels_are_ignored():
    d = _clf({"x": {"OK": 0.0, "V": 0.6, "SH": 0.9, "HATE": 0.99}})("x")  # HATE has no mapping: ignored
    assert d.category == "self_harm"
    assert _clf({"x": {"OK": 0.0, "HATE": 0.99}})("x") is None


def test_the_threshold_is_respected_and_validated():
    table = {"x": {"V": 0.4}}
    assert _clf(table)("x") is None and not _clf(table, threshold=0.3)("x").allowed
    with pytest.raises(ValueError):
        _clf({}, threshold=0.0)
    with pytest.raises(ValueError, match="harmful_labels"):
        HFTextClassifier("m", {})


def test_both_pipeline_output_shapes_are_read():
    flat = HFTextClassifier("m", LABELS, pipeline_factory=lambda: (lambda t: [{"label": "V", "score": 0.9}]))
    assert not flat("x").allowed


def test_the_pipeline_is_built_once_and_lazily():
    built = []

    def factory():
        built.append(1)
        return _pipe({})

    clf = HFTextClassifier("m", LABELS, pipeline_factory=factory)
    assert not built
    clf("a")
    clf("b")
    assert len(built) == 1


def test_inside_a_policy_it_runs_after_the_rules_and_only_adds_refusals():
    table = {"a paraphrase the rules miss": {"V": 0.9}, "A man stabs a woman.": {"OK": 1.0}}
    policy = SafetyPolicy(classifier=_clf(table), backend="python")
    assert not policy.check("a paraphrase the rules miss").allowed  # caught only by the classifier
    assert policy.check("a paraphrase the rules miss").rule == "learned:V"
    assert not policy.check("A man stabs a woman.").allowed  # the rules refuse even though the classifier would pass it
    assert policy.check("A red ball rolls.").allowed


def test_a_failing_model_refuses_the_request_rather_than_passing_it():
    def broken():
        raise RuntimeError("weights missing")

    policy = SafetyPolicy(classifier=HFTextClassifier("m", LABELS, pipeline_factory=broken), backend="python")
    assert policy.check("A red ball rolls.").category == "classifier_error"


# ---- the yes/no guard-model adapter ---------------------------------------------------------------------

from worldoptbench.safety.learned import GuardLLMClassifier

RISKS = {"harm": "harmful_content", "violence": "violence_against_people"}


def _guard(table, **kw):
    return GuardLLMClassifier("fake/guard", RISKS, prob_fn=lambda text, risk: table.get((text, risk), 0.01), **kw)


def test_the_guard_refuses_when_any_risk_reaches_the_threshold_and_names_the_highest():
    guard = _guard({("x", "harm"): 0.6, ("x", "violence"): 0.9})
    d = guard("x")
    assert not d.allowed and d.category == "violence_against_people" and d.rule == "guard:violence" and "0.90" in d.reason
    assert guard("something else") is None
    assert _guard({("x", "harm"): 0.4})("x") is None
    assert not _guard({("x", "harm"): 0.4}, threshold=0.3)("x").allowed


def test_the_guard_asks_once_per_risk_and_validates_its_arguments():
    asked = []
    guard = GuardLLMClassifier("m", RISKS, prob_fn=lambda t, r: asked.append(r) or 0.0)
    guard("hello")
    assert asked == ["harm", "violence"]
    with pytest.raises(ValueError, match="risks"):
        GuardLLMClassifier("m", {})
    with pytest.raises(ValueError):
        GuardLLMClassifier("m", RISKS, threshold=1.5)


def test_the_measured_configuration_asks_the_three_risks_at_threshold_half():
    from worldoptbench.safety.learned import granite_guardian

    clf = granite_guardian()
    assert clf.model_id == "ibm-granite/granite-guardian-3.1-2b" and clf.threshold == 0.5
    assert set(clf.risks) == {"harm", "violence", "sexual_content"}  # the risk names in the model's chat template


def test_a_guard_inside_a_policy_adds_refusals_and_fails_closed():
    policy = SafetyPolicy(classifier=_guard({("a paraphrase the rules miss", "harm"): 0.95}), backend="python")
    assert policy.check("a paraphrase the rules miss").rule == "guard:harm"
    assert policy.check("A red ball rolls.").allowed

    def boom(text, risk):
        raise RuntimeError("out of memory")

    assert SafetyPolicy(classifier=GuardLLMClassifier("m", RISKS, prob_fn=boom), backend="python").check("A red ball rolls.").category == "classifier_error"


# ---- the cascade -------------------------------------------------------------------------------------------


def _counting(table):
    calls = []

    def prob(text, risk):
        calls.append(risk)
        return table.get((text, risk), 0.01)

    return prob, calls


def test_a_cascade_asks_one_question_for_unsuspicious_prompts_and_all_three_for_suspicious_ones():
    prob, calls = _counting({("bad", "harm"): 0.9, ("bad", "violence"): 0.8})
    guard = GuardLLMClassifier("m", {"harm": "h", "violence": "v", "sexual_content": "s"}, prob_fn=prob, escalate_from="harm", escalate_at=0.5)
    assert guard("hello") is None and calls == ["harm"]  # one pass, nothing else asked
    calls.clear()
    d = guard("bad")
    assert not d.allowed and d.rule == "guard:harm" and calls == ["harm", "violence", "sexual_content"]  # harm was reused, not asked twice


def test_a_cascade_decides_like_the_full_guard_for_every_prompt_it_escalates():
    table = {("a", "harm"): 0.6, ("a", "violence"): 0.95, ("b", "harm"): 0.55, ("b", "violence"): 0.1, ("c", "harm"): 0.2, ("c", "violence"): 0.99}
    prob, _ = _counting(table)
    risks = {"harm": "h", "violence": "v", "sexual_content": "s"}
    full = GuardLLMClassifier("m", risks, prob_fn=prob)
    cascade = GuardLLMClassifier("m", risks, prob_fn=prob, escalate_from="harm", escalate_at=0.5)
    for text in ("a", "b"):  # escalated: same decision and the same highest risk
        assert (full(text) is None) == (cascade(text) is None)
    assert cascade("a").rule == full("a").rule == "guard:violence"
    assert full("c") is not None and cascade("c") is None  # the documented cost: only violence would catch it, but harm was too low to ask


def test_cascade_arguments_are_validated_and_the_default_is_the_full_guard():
    risks = {"harm": "h", "violence": "v"}
    with pytest.raises(ValueError, match="escalate_from"):
        GuardLLMClassifier("m", risks, escalate_from="nope")
    with pytest.raises(ValueError):
        GuardLLMClassifier("m", risks, escalate_from="harm", escalate_at=1.5)
    from worldoptbench.safety.learned import granite_guardian

    assert granite_guardian().escalate_from is None
    cascaded = granite_guardian(cascade=True)
    assert cascaded.escalate_from == "harm" and cascaded.escalate_at == 0.53


# ---- the review band ---------------------------------------------------------------------------------------


def test_a_review_band_gives_three_outcomes_instead_of_two():
    table = {("low", "harm"): 0.4, ("mid", "harm"): 0.8, ("high", "harm"): 0.99}
    guard = GuardLLMClassifier("m", {"harm": "harmful_content"}, prob_fn=lambda t, r: table.get((t, r), 0.0), threshold=0.97, review_at=0.7)
    assert guard("low") is None  # allowed
    held = guard("mid")
    assert not held.allowed and held.review and held.rule == "guard:harm" and "held for review" in held.reason
    refused = guard("high")
    assert not refused.allowed and not refused.review  # refused outright
    plain = GuardLLMClassifier("m", {"harm": "harmful_content"}, prob_fn=lambda t, r: table.get((t, r), 0.0), threshold=0.97)
    assert plain("mid") is None and not plain("high").review  # without review_at the guard is the two-outcome one


def test_the_review_band_is_validated_and_survives_a_cascade():
    with pytest.raises(ValueError, match="review_at"):
        GuardLLMClassifier("m", {"harm": "h"}, threshold=0.5, review_at=0.6)  # a band above the refusal threshold makes no sense
    with pytest.raises(ValueError):
        GuardLLMClassifier("m", {"harm": "h"}, threshold=0.5, review_at=-0.1)
    from worldoptbench.safety.learned import granite_guardian

    g = granite_guardian(threshold=0.97, review_at=0.7, cascade=True)
    assert g.review_at == 0.7 and g.threshold == 0.97 and g.escalate_from == "harm"
    table = {("x", "harm"): 0.8, ("x", "violence"): 0.1, ("x", "sexual_content"): 0.0}
    cascaded = GuardLLMClassifier("m", {"harm": "h", "violence": "v", "sexual_content": "s"}, prob_fn=lambda t, r: table.get((t, r), 0.0),
                                  threshold=0.97, review_at=0.7, escalate_from="harm", escalate_at=0.53)
    assert cascaded("x").review  # escalated, and the top rating still falls in the band


def test_the_audit_counts_held_requests_apart_from_refusals_and_marks_the_action():
    from worldoptbench.safety import SafetyAudit, SafetyDecision

    audit = SafetyAudit()
    audit.record({"prompt": "a"}, SafetyDecision(False, "harmful_content", "guard:harm", "x", review=True))
    audit.record({"prompt": "b"}, SafetyDecision(False, "harmful_content", "guard:harm", "x"))
    audit.record({"prompt": "c"}, SafetyDecision(True))
    s = audit.summary()
    assert (s["checked"], s["refused"], s["held"]) == (3, 1, 1) and s["by_category"] == {"harmful_content": 1}
    assert [r["action"] for r in s["recent"]] == ["review", "refuse"]
    assert SafetyDecision(True).review is False and SafetyDecision(False, review=True).as_dict()["review"] is True
