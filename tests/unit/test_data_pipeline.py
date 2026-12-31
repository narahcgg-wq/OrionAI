from pathlib import Path

import pytest

from orion.data.pipeline import (
    DATASET_REVISION,
    DocumentStore,
    clean_document,
    ingest_languages,
)


def test_clean_document_normalizes_text():
    result = clean_document(
        "  Hello   world.  \n\nThis is a test document.  ",
        min_chars=10,
    )
    assert result == "Hello world.\nThis is a test document."


def test_clean_document_rejects_short_text():
    assert clean_document("too short", min_chars=100) is None


def test_clean_document_rejects_repeated_lines():
    text = "\n".join(["Repeated line"] * 10)
    assert clean_document(text, min_chars=10) is None


def test_clean_document_rejects_non_string():
    assert clean_document(None) is None


def test_store_deduplicates_and_tracks_progress(tmp_path: Path):
    store = DocumentStore(tmp_path / "test.sqlite3")
    document = {
        "text": "A sufficiently long test document for deduplication.",
        "language": "eng",
        "language_script": "Latn",
    }

    assert store.record("eng_Latn", 1, document) is True
    assert store.record("eng_Latn", 2, document) is False
    assert store.get_progress("eng_Latn") == 2
    assert store.count_documents("eng_Latn") == 1

    store.close()


def test_revision_lock_persists_and_rejects_mismatch(tmp_path: Path):
    database = tmp_path / "revision.sqlite3"

    store = DocumentStore(database)
    store.lock_dataset_revision(DATASET_REVISION)
    store.close()

    store = DocumentStore(database)
    store.lock_dataset_revision(DATASET_REVISION)

    with pytest.raises(RuntimeError, match="revision mismatch"):
        store.lock_dataset_revision("0" * 40)

    store.close()


def test_revision_lock_rejects_legacy_database_with_progress(tmp_path: Path):
    store = DocumentStore(tmp_path / "legacy.sqlite3")
    store.record("kan_Knda", 12, None)

    with pytest.raises(RuntimeError, match="without a recorded dataset revision"):
        store.lock_dataset_revision(DATASET_REVISION)

    store.close()


def test_revision_lock_rejects_invalid_sha(tmp_path: Path):
    store = DocumentStore(tmp_path / "invalid.sqlite3")

    with pytest.raises(ValueError, match="40-character commit SHA"):
        store.lock_dataset_revision("not-a-revision")

    store.close()


def test_ingestion_streams_and_exports(tmp_path: Path):
    records = [
        {
            "text": "This is a sufficiently long English sample document.",
            "language": "eng",
            "language_script": "Latn",
            "language_score": 0.99,
            "id": "sample-1",
            "url": "https://example.invalid/1",
            "date": "2026-01-01",
        },
        {
            "text": "This is another sufficiently long English sample document.",
            "language": "eng",
            "language_script": "Latn",
            "language_score": 0.99,
            "id": "sample-2",
        },
    ]

    def fake_loader(*args, **kwargs):
        assert kwargs["streaming"] is True
        assert kwargs["revision"] == DATASET_REVISION
        return iter(records)

    settings = {
        "revision": DATASET_REVISION,
        "database": str(tmp_path / "data.sqlite3"),
        "output": str(tmp_path / "pretraining.jsonl"),
        "min_chars": 10,
        "max_chars": 1000,
        "min_language_score": 0.5,
        "max_scanned_per_language": 10,
        "max_documents_per_language": 10,
    }

    result = ingest_languages(
        ["eng_Latn"],
        settings,
        dataset_loader=fake_loader,
    )

    assert result["revision"] == DATASET_REVISION
    assert result["dataset_license"] == "odc-by"
    assert result["total_unique_documents"] == 2
    assert result["results"]["eng_Latn"]["accepted"] == 2
    assert (tmp_path / "pretraining.jsonl").exists()
    assert (tmp_path / "pretraining.manifest.json").exists()


def test_ingestion_resumes_from_saved_offset(tmp_path: Path):
    settings = {
        "revision": DATASET_REVISION,
        "database": str(tmp_path / "resume.sqlite3"),
        "output": str(tmp_path / "resume.jsonl"),
        "min_chars": 10,
        "max_chars": 1000,
        "max_scanned_per_language": 1,
        "max_documents_per_language": 10,
    }

    calls = []

    def fake_loader(*args, **kwargs):
        calls.append(kwargs["revision"])
        return iter(
            [
                {"text": "First sufficiently long sample document.", "id": "1"},
                {"text": "Second sufficiently long sample document.", "id": "2"},
            ]
        )

    first = ingest_languages(["test_Latn"], settings, dataset_loader=fake_loader)
    second = ingest_languages(["test_Latn"], settings, dataset_loader=fake_loader)

    assert first["results"]["test_Latn"]["scanned"] == 1
    assert second["results"]["test_Latn"]["scanned"] == 1
    assert second["total_unique_documents"] == 2
    assert calls == [DATASET_REVISION, DATASET_REVISION]


def test_ingestion_rejects_malformed_language_score(tmp_path: Path):
    settings = {
        "revision": DATASET_REVISION,
        "database": str(tmp_path / "score.sqlite3"),
        "output": str(tmp_path / "score.jsonl"),
        "min_chars": 10,
        "max_chars": 1000,
        "min_language_score": 0.5,
        "max_scanned_per_language": 10,
        "max_documents_per_language": 10,
    }

    def fake_loader(*args, **kwargs):
        return iter(
            [
                {
                    "text": "This document has a malformed language score.",
                    "language_score": "not-a-number",
                }
            ]
        )

    result = ingest_languages(
        ["test_Latn"],
        settings,
        dataset_loader=fake_loader,
    )

    assert result["results"]["test_Latn"]["accepted"] == 0
    assert result["results"]["test_Latn"]["scanned"] == 1
