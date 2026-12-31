"""Data ingestion and preprocessing for ORION."""

from .pipeline import clean_document, discover_languages, ingest_languages

__all__ = ["clean_document", "discover_languages", "ingest_languages"]
