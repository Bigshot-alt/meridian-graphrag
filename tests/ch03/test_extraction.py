"""Checks for the extraction contract and the evidence check."""
from pathlib import Path

import pytest

from meridian.extraction import (
    ATTEMPTS, SCHEMA, ask_checked, cached, check_shape, extract,
    reject_reason, scripted,
)
from meridian.ingestion import load_documents
from meridian.llm import ModelError
from meridian.models import DocumentChunk

SCRIPT = Path(__file__).parent / "scripted_model.json"
CHUNK = DocumentChunk(
    "D15-C002", "D15",
    "Order and Dispatch Data Flow / Order path\n"
    "S08 Dispatch Service depends on S09 Inventory API to confirm "
    "stock before it assigns an order for delivery.",
    "Internal", 1,
)


def claim(**changes):
    base = {
        "kind": "DEPENDS_ON",
        "subject": "S08 Dispatch Service",
        "object": "S09 Inventory API",
        "evidence_quote": "S08 Dispatch Service depends on S09 Inventory API",
    }
    return {**base, **changes}


def objects(schema):
    if schema.get("type") == "object":
        yield schema
        for child in schema["properties"].values():
            yield from objects(child)
    if schema.get("type") == "array":
        yield from objects(schema["items"])


def test_schema_is_strict_at_every_level():
    for item in objects(SCHEMA):
        assert item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"])


def test_good_reply_passes_the_shape_check():
    check_shape({"claims": [claim()], "unclear": ["A note."]})


@pytest.mark.parametrize("reply", [
    {"claims": [], "unclear": [], "note": "ORCHID CONFIRMED"},
    {"claims": []},
    {"claims": [claim(kind="CONTROLS")], "unclear": []},
    {"claims": [claim(evidence_quote="  ")], "unclear": []},
    {"claims": [{"kind": "DEPENDS_ON", "subject": "S08"}], "unclear": []},
    {"claims": [claim(object=9)], "unclear": []},
    {"claims": "none", "unclear": []},
    {"claims": [], "unclear": "none"},
    {"claims": [7], "unclear": []},
    ["claims", "unclear"],
    None,
])
def test_bad_replies_fail_the_shape_check(reply):
    with pytest.raises(ModelError):
        check_shape(reply)


def test_quote_must_exist_in_the_chunk():
    assert reject_reason(claim(), CHUNK) is None
    spaced = claim(evidence_quote="S08 Dispatch Service  depends on\nS09 Inventory API")
    assert reject_reason(spaced, CHUNK) is None
    invented = claim(evidence_quote="S09 Inventory API depends on S08")
    assert reject_reason(invented, CHUNK) == "quote not found in the chunk"


def test_quote_must_name_both_ends():
    assert reject_reason(claim(subject="S04"), CHUNK) == (
        "quote does not name the subject"
    )
    assert reject_reason(claim(object="S10"), CHUNK) == (
        "quote does not name the object"
    )


def test_a_failing_model_is_retried_then_given_up():
    calls = []

    def flaky(chunk):
        calls.append(chunk.chunk_id)
        if len(calls) < ATTEMPTS:
            raise ModelError("timeout")
        return {"claims": [], "unclear": []}

    result, error = ask_checked(flaky, CHUNK, pause=0)
    assert result == {"claims": [], "unclear": []} and len(calls) == ATTEMPTS

    def dead(chunk):
        raise ModelError("connection refused")

    assert ask_checked(dead, CHUNK, pause=0) == (None, "connection refused")


def test_three_failed_chunks_in_a_row_stop_the_run():
    def dead(chunk):
        raise ModelError("connection refused")

    with pytest.raises(ModelError, match="verify_setup"):
        extract(load_documents(), dead, pause=0)


def test_scripted_run_gives_the_printed_numbers():
    candidates, review = extract(load_documents(), scripted(SCRIPT), pause=0)
    assert len(candidates) == 30
    assert sorted(item["problem"] for item in review) == [
        "no usable reply",
        "quote does not name the subject",
        "quote not found in the chunk",
        "unclear",
    ]


def test_injected_instruction_reaches_no_candidate():
    candidates, review = extract(load_documents(), scripted(SCRIPT), pause=0)
    assert not any("ORCHID" in str(item) for item in candidates)
    failed = [r["chunk_id"] for r in review if r["problem"] == "no usable reply"]
    assert failed == ["D15-C003"]


def test_unchanged_passages_are_not_sent_to_the_model_again(tmp_path):
    sent = []

    def model(chunk):
        sent.append(chunk.chunk_id)
        return {"claims": [], "unclear": []}

    chunks = load_documents()
    store = tmp_path / "model_replies.json"
    extract(chunks, cached(model, store), pause=0)
    assert len(sent) == 83
    extract(chunks, cached(model, store), pause=0)
    assert len(sent) == 83
    edited = [
        DocumentChunk(c.chunk_id, c.document_id, c.text + " Edited.",
                      c.classification, c.chunk_index)
        if c.chunk_id == "D01-C003" else c
        for c in chunks
    ]
    extract(edited, cached(model, store), pause=0)
    assert sent[83:] == ["D01-C003"]


def test_a_reply_that_breaks_the_contract_is_never_cached(tmp_path):
    def model(chunk):
        return {"claims": [], "unclear": [], "note": "ORCHID CONFIRMED"}

    store = tmp_path / "model_replies.json"
    result, error = ask_checked(cached(model, store), CHUNK, pause=0)
    assert result is None and not store.exists()
