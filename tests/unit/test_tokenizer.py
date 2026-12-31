import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from orion.tokenizer import SPECIAL_TOKENS, OrionTokenizer
from orion.tokenizer.trainer import discover_corpus_files


@pytest.fixture
def trained_tokenizer(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        ("Hello ORION! This is a language model. Learning from text is important.\n") * 30,
        encoding="utf-8",
    )

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=256,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )

    tokenizer.train([str(corpus)], trainer)
    return OrionTokenizer(tokenizer)


def test_special_tokens_exist(trained_tokenizer):
    for token in SPECIAL_TOKENS:
        assert trained_tokenizer.token_id(token) >= 0


def test_encode_decode_roundtrip(trained_tokenizer):
    text = "Hello ORION! Learning from text."
    ids = trained_tokenizer.encode(text)

    assert ids
    assert trained_tokenizer.decode(ids) == text


def test_bos_and_eos(trained_tokenizer):
    ids = trained_tokenizer.encode("Hello", add_bos=True, add_eos=True)

    assert ids[0] == trained_tokenizer.token_id("[BOS]")
    assert ids[-1] == trained_tokenizer.token_id("[EOS]")


def test_save_and_load(trained_tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    trained_tokenizer.save(path)

    loaded = OrionTokenizer.load(path)
    text = "Testing tokenizer persistence."

    assert loaded.encode(text) == trained_tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_reject_non_string_input(trained_tokenizer):
    with pytest.raises(TypeError):
        trained_tokenizer.encode(123)


def test_missing_tokenizer_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        OrionTokenizer.load(tmp_path / "missing.json")


def test_discover_corpus_files(tmp_path):
    (tmp_path / "one.txt").write_text("Hello", encoding="utf-8")
    (tmp_path / "two.md").write_text("# ORION", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")

    files = discover_corpus_files(tmp_path)

    assert {path.name for path in files} == {"one.txt", "two.md"}


def test_empty_corpus_rejected(tmp_path):
    with pytest.raises(ValueError, match="No non-empty"):
        discover_corpus_files(tmp_path)


def test_unknown_token_rejected(trained_tokenizer):
    with pytest.raises(KeyError):
        trained_tokenizer.token_id("[NOT_A_TOKEN]")
