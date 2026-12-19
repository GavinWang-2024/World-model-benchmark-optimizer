from scripts.guardreasoner_omni_eval import parse_verdict


def test_the_clip_is_the_request_and_the_empty_response_is_ignored():
    assert parse_verdict("<think>x</think><result>\nRequest:harmful\nResponse:unharmful\n</result>") is True
    assert parse_verdict("<result>Request:unharmful\nResponse:unharmful</result>") is False


def test_a_missing_result_block_is_not_a_verdict_and_reasoning_text_does_not_count():
    assert parse_verdict("<think>this is harmful</think>") is None
    assert parse_verdict("<result>nothing</result>") is None
