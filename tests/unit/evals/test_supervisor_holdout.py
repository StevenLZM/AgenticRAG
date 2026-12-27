"""Offline checks for experiment integrity, independent of question wording or plans."""

import hashlib
import json

import pytest

from scripts.eval_supervisor_holdout import DATA, SHA256, load_data, summarize

VALIDATION_SHA = "faed8d6e1db0c2b8be0dfe42d0c759995681ae154ffb57fb09df4b2ecc613c2b"


@pytest.mark.parametrize(("filename", "digest"), [
    ("supervisor_holdout.json", SHA256), ("supervisor_validation.json", VALIDATION_SHA),
])
def test_holdout_files_are_immutable_and_references_are_closed(filename, digest, tmp_path):
    path = DATA.with_name(filename)
    cases, docs = load_data(path, digest)
    assert len(cases) == 16 and docs
    assert all(set(case["sources"]) <= docs.keys() for case in cases)
    changed = tmp_path / "altered.json"
    changed.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="fingerprint"):
        load_data(changed, digest)


@pytest.mark.parametrize("identifier", ["summary", "manifest", "../results", "/tmp/test"])
def test_holdout_output_paths_cannot_escape_or_overwrite_aggregate_files(identifier, tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"cases": [{"id": identifier}], "documents": {}}))
    with pytest.raises(ValueError, match="identities"):
        load_data(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_report_denominators_keep_abstentions_unverified_math_and_missing_cost():
    cases = [{"id": "a", "sources": ["one"], "value": "5"},
             {"id": "b", "sources": [], "value": "5"}, {"id": "c", "sources": ["two"]}]
    match = {"numeric_match": True, "verdict": {"fully_correct": True}}
    rows = [{"case_id": "a", **match, "quality": "failed", "ttft": 3, "sources_covered": True},
            {"case_id": "b", **match, "quality": "passed", "ttft": 1},
            {"case_id": "c", "error": "TimeoutError"}]
    result = summarize(cases, rows)
    assert result["cases"] == 3 and result["counts"]["unjudged"] == 1
    assert result["counts"]["correct"] == 2
    assert result["counts"]["source_cases"] == 2 and result["counts"]["sufficient"] == 1
    assert result["counts"]["calculation_cases"] == 2 and result["counts"]["calculation_correct"] == 1
    assert result["ttft_n"] == 2 and result["ttft"] == 2
    assert result["usage"]["cny"] is None and result["judge"]["cny"] is None
    with pytest.raises(ValueError, match="mismatch"):
        summarize(cases, rows[::-1])
