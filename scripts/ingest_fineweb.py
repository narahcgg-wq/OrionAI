from __future__ import annotations

import argparse
import json

from orion.data.pipeline import (
    discover_languages,
    ingest_languages,
    load_settings,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream selected FineWeb2 language datasets into ORION."
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument(
        "--languages",
        help="Comma-separated language-script configs, e.g. kan_Knda,hin_Deva",
    )
    parser.add_argument(
        "--discover-all",
        action="store_true",
        help="Discover available FineWeb2 configurations.",
    )
    parser.add_argument(
        "--max-languages",
        type=int,
        help="Maximum configurations to process after discovery.",
    )
    parser.add_argument("--scan-limit", type=int)
    parser.add_argument("--document-limit", type=int)
    args = parser.parse_args()

    settings = load_settings(args.config)

    if args.discover_all:
        configs = discover_languages(settings.get("dataset"))
    elif args.languages:
        configs = [item.strip() for item in args.languages.split(",") if item.strip()]
    else:
        configs = settings.get("language_configs", [])

    if not configs:
        parser.error("No language configurations selected.")

    max_languages = args.max_languages
    if max_languages is None:
        max_languages = int(settings.get("max_languages", len(configs)))

    if max_languages <= 0:
        parser.error("--max-languages must be positive.")

    configs = configs[:max_languages]

    if args.scan_limit is not None:
        settings["max_scanned_per_language"] = args.scan_limit
    if args.document_limit is not None:
        settings["max_documents_per_language"] = args.document_limit

    print(f"Dataset: {settings.get('dataset')}")
    print(f"Configurations selected: {len(configs)}")
    print("Languages:", ", ".join(configs))

    result = ingest_languages(configs, settings)
    print("\nIngestion summary:")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
