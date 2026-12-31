import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from .core import SPECIAL_TOKENS

SUPPORTED_EXTENSIONS = {".txt", ".md", ".text"}


def discover_corpus_files(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    if not corpus_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {corpus_dir}")

    files = sorted(
        path
        for path in corpus_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and path.stat().st_size > 0
    )

    if not files:
        raise ValueError(f"No non-empty .txt, .md or .text files found in {corpus_dir}")

    return files


def train_tokenizer(
    corpus_dir: str | Path,
    output_path: str | Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> int:
    corpus_dir = Path(corpus_dir)
    output_path = Path(output_path)

    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("Vocabulary size must exceed the special token count")

    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1")

    files = discover_corpus_files(corpus_dir)

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"Training files: {len(files)}")
    print(f"Target vocabulary: {vocab_size:,}")

    tokenizer.train(
        files=[str(path) for path in files],
        trainer=trainer,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))

    actual_size = tokenizer.get_vocab_size()

    metadata = {
        "tokenizer": "ORION BPE",
        "version": "V1",
        "algorithm": "Byte-Level BPE",
        "target_vocab_size": vocab_size,
        "actual_vocab_size": actual_size,
        "min_frequency": min_frequency,
        "special_tokens": SPECIAL_TOKENS,
        "training_files": len(files),
    }

    metadata_path = output_path.with_name("tokenizer_config.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Actual vocabulary: {actual_size:,}")
    print(f"Saved tokenizer: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    if actual_size < vocab_size:
        print(
            "WARNING: Corpus did not produce the full target vocabulary. "
            "More diverse training text may be needed."
        )

    return actual_size


def main():
    parser = argparse.ArgumentParser(description="Train the ORION Byte-Level BPE tokenizer.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/tokenizer/tokenizer.json"),
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)

    args = parser.parse_args()

    train_tokenizer(
        corpus_dir=args.corpus,
        output_path=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
