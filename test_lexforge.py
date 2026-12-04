"""Automated tests for LexForge.

Run with:  python -m pytest -v
These tests use only the built-in SYNTHETIC (fictional) demo corpus.
"""
import json

import test_lexforge.py

VALID_RECORD = {
    "source_id": "TEST-001",
    "jurisdiction": "Testland",
    "law_name": "Test Act",
    "provision": "Section 1",
    "exact_text": "Data must be stored locally.  Keep   exact spacing.",
    "topic": "storage",
    "effective_date": "2026-01-01",
}


# ---------- Corpus validation ----------

def test_valid_record_is_accepted():
    records, errors = app.validate_and_build_records([dict(VALID_RECORD)], "test")
    assert errors == []
    assert len(records) == 1
    assert records[0].source_id == "TEST-001"


def test_exact_text_is_preserved_verbatim():
    records, _ = app.validate_and_build_records([dict(VALID_RECORD)], "test")
    assert records[0].exact_text == VALID_RECORD["exact_text"]


def test_missing_required_field_is_rejected():
    bad = dict(VALID_RECORD)
    del bad["effective_date"]
    records, errors = app.validate_and_build_records([bad], "test")
    assert records == []
    assert "effective_date" in errors[0]


def test_empty_required_field_is_rejected():
    bad = dict(VALID_RECORD, exact_text="   ")
    records, errors = app.validate_and_build_records([bad], "test")
    assert records == []
    assert "exact_text" in errors[0]


def test_empty_corpus_is_rejected():
    records, errors = app.validate_and_build_records([], "test")
    assert records == []
    assert errors


def test_non_dict_row_is_rejected():
    records, errors = app.validate_and_build_records(["not a dict"], "test")
    assert records == []
    assert errors


def test_topic_aliases_are_normalized():
    assert app.normalize_topic("Erasure") == "deletion"
    assert app.normalize_topic("data residency") == "data_storage"
    assert app.normalize_topic("audit") == "audit_access"


# ---------- File parsing ----------

def test_parse_json_array():
    data = json.dumps([VALID_RECORD]).encode("utf-8")
    records, errors = app.parse_uploaded_corpus("corpus.json", data)
    assert errors == []
    assert len(records) == 1


def test_parse_json_object_with_records_key():
    data = json.dumps({"records": [VALID_RECORD]}).encode("utf-8")
    records, errors = app.parse_uploaded_corpus("corpus.json", data)
    assert errors == []
    assert len(records) == 1


def test_parse_invalid_json_gives_clear_error():
    records, errors = app.parse_uploaded_corpus("corpus.json", b"{not valid json")
    assert records == []
    assert "Invalid JSON" in errors[0]


def test_parse_csv():
    header = ",".join(app.REQUIRED_CORPUS_FIELDS)
    row = ",".join(VALID_RECORD[f].replace(",", ";") for f in app.REQUIRED_CORPUS_FIELDS)
    records, errors = app.parse_uploaded_corpus("c.csv", f"{header}\n{row}\n".encode("utf-8"))
    assert errors == []
    assert len(records) == 1


def test_csv_missing_column_is_rejected():
    records, errors = app.parse_uploaded_corpus("c.csv", b"source_id,jurisdiction\nA,B\n")
    assert records == []
    assert "missing required column" in errors[0]


def test_unsupported_extension_is_rejected():
    records, errors = app.parse_uploaded_corpus("corpus.txt", b"hello")
    assert records == []
    assert "Unsupported" in errors[0]


# ---------- Built-in demo corpus ----------

def test_demo_corpus_loads_ten_provisions_in_three_jurisdictions():
    records = app.build_synthetic_demo_records()
    assert len(records) == 10
    assert len({r.jurisdiction for r in records}) == 3


def test_demo_corpus_is_labelled_synthetic():
    for r in app.build_synthetic_demo_records():
        assert "SYNTHETIC" in r.law_name.upper()


# ---------- Search ----------

def test_search_only_returns_selected_jurisdictions():
    corpus = app.build_synthetic_demo_records()
    chosen = [corpus[0].jurisdiction]
    results = app.search_corpus(corpus, "store data domestic servers", chosen, ["data_storage"])
    assert results
    assert all(r.jurisdiction in chosen for r in results)


def test_search_preserves_exact_text():
    corpus = app.build_synthetic_demo_records()
    originals = {r.source_id: r.exact_text for r in corpus}
    results = app.search_corpus(corpus, "store data domestic servers", [], ["data_storage"])
    for r in results:
        assert r.exact_text == originals[r.source_id]


# ---------- Conflict analysis (the three demo scenarios) ----------

def _run(key):
    sc = app.DEMO_SCENARIOS[key]
    corpus = app.build_synthetic_demo_records()
    return app.run_conflict_analysis(
        corpus, sc["feature"], sc["jurisdictions"], sc["topics"], "test"
    )


def test_scenario_1_finds_localization_vs_audit_conflict():
    result = _run("scenario_1")
    classes = {c.classification for c in result.conflicts}
    assert "Direct Contradiction" in classes
    assert any(c.rule_id == "RULE-01" for c in result.conflicts)
    assert not result.insufficient_evidence


def test_scenario_2_flags_erasure_vs_retention_and_mandatory_rights():
    result = _run("scenario_2")
    assert any(c.rule_id == "RULE-02" for c in result.conflicts)
    assert result.mandatory_rights_summary  # safeguard: mandatory obligations surfaced


def test_scenario_3_reports_insufficient_evidence():
    result = _run("scenario_3")
    assert result.insufficient_evidence
    assert result.conflicts == []


def test_every_finding_cites_source_provisions():
    result = _run("scenario_1")
    for c in result.conflicts:
        assert c.record_a.source_id
        assert c.record_b.source_id
        assert c.excerpt_a and c.excerpt_b


def test_recommendations_require_legal_validation():
    result = _run("scenario_1")
    assert result.recommendations
    for rec in result.recommendations:
        assert "Legal Validation" in rec.validation_status


def test_result_includes_rule_based_limitations():
    result = _run("scenario_1")
    assert any("Rule-based" in text for text in result.limitations)


# ---------- Amendment comparison ----------

def test_amendment_diff_runs_and_returns_a_dict():
    before = _run("scenario_2")
    after = _run("scenario_2")
    diff = app.compute_amendment_diff(before, after)
    assert isinstance(diff, dict)


# ---------- Reports ----------

def test_markdown_report_contains_disclaimer_text():
    report = app.build_markdown_report(_run("scenario_1"))
    assert "not legal advice" in report.lower()


def test_json_report_is_valid_json():
    report = app.build_json_report(_run("scenario_1"))
    parsed = json.loads(report)
    assert isinstance(parsed, dict)
