from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

DATASET = "HuggingFaceFW/fineweb-2"
DATASET_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def load_settings(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    if not isinstance(settings, dict):
        raise TypeError("Expected a YAML mapping.")

    return settings


def discover_languages(dataset: str = DATASET) -> list[str]:
    from datasets import get_dataset_config_names

    return sorted(get_dataset_config_names(dataset))


def clean_document(
    value: Any,
    *,
    min_chars: int = 100,
    max_chars: int = 20_000,
    max_line_repeat_ratio: float = 0.5,
) -> str | None:
    if not isinstance(value, str):
        return None

    text = unicodedata.normalize("NFC", value)
    text = text.replace("\x00", "")
    text = "".join(char for char in text if char in "\n\t" or unicodedata.category(char)[0] != "C")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    text = "\n".join(lines).strip()

    if len(text) < min_chars or len(text) > max_chars:
        return None

    if lines:
        repeated_ratio = 1 - (len(set(lines)) / len(lines))
        if repeated_ratio > max_line_repeat_ratio:
            return None

    return text or None


class DocumentStore:
    """SQLite-backed deduplication, revision locking and progress tracking."""

    def __init__(self, database: str | Path) -> None:
        self.path = Path(database)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_hash TEXT NOT NULL UNIQUE,
                config TEXT NOT NULL,
                language TEXT,
                script TEXT,
                language_score REAL,
                text TEXT NOT NULL,
                source_id TEXT,
                url TEXT,
                date TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_documents_config
            ON documents(config);

            CREATE TABLE IF NOT EXISTS progress (
                config TEXT PRIMARY KEY,
                scanned INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def lock_dataset_revision(self, revision: str) -> None:
        """Bind this database to one immutable dataset revision."""
        if not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision):
            raise ValueError("Dataset revision must be a 40-character commit SHA.")

        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = 'dataset_revision'"
        ).fetchone()

        if row is not None:
            stored_revision = str(row[0])
            if stored_revision != revision:
                raise RuntimeError(
                    "Dataset revision mismatch: database is locked to "
                    f"{stored_revision}, but configuration requests {revision}. "
                    "Use the original revision or create a separate database."
                )
            return

        documents = self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        progress = self.connection.execute("SELECT COUNT(*) FROM progress").fetchone()[0]

        if documents or progress:
            raise RuntimeError(
                "This database contains existing ingestion data without a "
                "recorded dataset revision. Refusing to guess its source. "
                "Use a new database or explicitly migrate the old data."
            )

        with self.connection:
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                ("dataset_revision", revision),
            )

    def get_progress(self, config: str) -> int:
        row = self.connection.execute(
            "SELECT scanned FROM progress WHERE config = ?", (config,)
        ).fetchone()
        return int(row[0]) if row else 0

    def count_documents(self, config: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) FROM documents WHERE config = ?", (config,)
        ).fetchone()
        return int(row[0])

    def record(
        self,
        config: str,
        scanned: int,
        document: dict[str, Any] | None,
    ) -> bool:
        inserted = False

        with self.connection:
            if document is not None:
                content_hash = hashlib.sha256(document["text"].encode("utf-8")).hexdigest()

                cursor = self.connection.execute(
                    """
                    INSERT OR IGNORE INTO documents
                    (content_hash, config, language, script, language_score,
                     text, source_id, url, date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        content_hash,
                        config,
                        document.get("language"),
                        document.get("language_script"),
                        document.get("language_score"),
                        document["text"],
                        document.get("id"),
                        document.get("url"),
                        document.get("date"),
                    ),
                )
                inserted = cursor.rowcount == 1

            self.connection.execute(
                """
                INSERT INTO progress(config, scanned)
                VALUES (?, ?)
                ON CONFLICT(config) DO UPDATE SET scanned = excluded.scanned
                """,
                (config, scanned),
            )

        return inserted

    def export_jsonl(self, output: str | Path) -> int:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")

        count = 0
        with temporary.open("w", encoding="utf-8") as file:
            cursor = self.connection.execute(
                """
                SELECT config, language, script, language_score,
                       text, source_id, url, date
                FROM documents ORDER BY id
                """
            )

            for row in cursor:
                record = {
                    "config": row[0],
                    "language": row[1],
                    "language_script": row[2],
                    "language_score": row[3],
                    "text": row[4],
                    "source_id": row[5],
                    "url": row[6],
                    "date": row[7],
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

        temporary.replace(destination)
        return count

    def close(self) -> None:
        self.connection.close()


def ingest_languages(
    configs: list[str],
    settings: dict[str, Any],
    *,
    dataset_loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if dataset_loader is None:
        from datasets import load_dataset

        dataset_loader = load_dataset

    dataset_name = settings.get("dataset", DATASET)
    revision = settings.get("revision", DATASET_REVISION)

    if not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision):
        raise ValueError("Invalid or missing dataset revision.")

    minimum = int(settings.get("min_chars", 100))
    maximum = int(settings.get("max_chars", 20_000))
    repeat_limit = float(settings.get("max_line_repeat_ratio", 0.5))
    score_limit = float(settings.get("min_language_score", 0.0))
    scan_limit = int(settings.get("max_scanned_per_language", 1000))
    document_limit = int(settings.get("max_documents_per_language", 250))

    if min(minimum, maximum, scan_limit, document_limit) <= 0:
        raise ValueError("Invalid ingestion limits.")
    if minimum > maximum:
        raise ValueError("Invalid character limits.")
    if not 0 <= repeat_limit <= 1 or not 0 <= score_limit <= 1:
        raise ValueError("Invalid quality thresholds.")

    database = settings.get("database", "data/processed/orion_data.sqlite3")
    output = settings.get("output", "data/processed/pretraining.jsonl")
    dataset_license = settings.get("dataset_license", "odc-by")

    store = DocumentStore(database)
    results: dict[str, Any] = {}

    try:
        # This happens before reading or modifying any progress offsets.
        store.lock_dataset_revision(revision)

        for config in configs:
            start_offset = store.get_progress(config)
            existing = store.count_documents(config)
            remaining = max(0, document_limit - existing)

            scanned_this_run = 0
            accepted_this_run = 0

            if remaining == 0:
                results[config] = {
                    "status": "limit_reached",
                    "scanned": 0,
                    "accepted": 0,
                }
                continue

            try:
                stream = dataset_loader(
                    dataset_name,
                    name=config,
                    split="train",
                    streaming=True,
                    revision=revision,
                )

                iterator = iter(stream)

                for _ in range(start_offset):
                    try:
                        next(iterator)
                    except StopIteration:
                        break

                while scanned_this_run < scan_limit and accepted_this_run < remaining:
                    try:
                        raw = next(iterator)
                    except StopIteration:
                        break

                    scanned_this_run += 1
                    absolute_offset = start_offset + scanned_this_run

                    score = raw.get("language_score")
                    score_passes = score is None

                    if score is not None:
                        try:
                            numeric_score = float(score)
                            score_passes = (
                                math.isfinite(numeric_score) and numeric_score >= score_limit
                            )
                        except (TypeError, ValueError):
                            score_passes = False

                    document = None
                    if score_passes:
                        cleaned = clean_document(
                            raw.get("text"),
                            min_chars=minimum,
                            max_chars=maximum,
                            max_line_repeat_ratio=repeat_limit,
                        )

                        if cleaned is not None:
                            document = dict(raw)
                            document["text"] = cleaned

                    if store.record(config, absolute_offset, document):
                        accepted_this_run += 1

                results[config] = {
                    "status": "success",
                    "scanned": scanned_this_run,
                    "accepted": accepted_this_run,
                    "total_for_config": store.count_documents(config),
                    "source_offset": store.get_progress(config),
                }

            except Exception as error:
                results[config] = {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "scanned": scanned_this_run,
                    "accepted": accepted_this_run,
                }

        total = store.export_jsonl(output)

        manifest = {
            "dataset": dataset_name,
            "revision": revision,
            "dataset_license": dataset_license,
            "created_at": datetime.now(UTC).isoformat(),
            "configs_requested": configs,
            "total_unique_documents": total,
            "results": results,
        }

        manifest_path = Path(output).with_suffix(".manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return manifest

    finally:
        store.close()
