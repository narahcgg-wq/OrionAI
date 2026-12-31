from pathlib import Path

from tokenizers import Tokenizer

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[SYSTEM]",
    "[USER]",
    "[ASSISTANT]",
    "[TOOL]",
]


class OrionTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

        self.special_ids = {}
        for token in SPECIAL_TOKENS:
            token_id = tokenizer.token_to_id(token)
            if token_id is None:
                raise ValueError(f"Missing required special token: {token}")
            self.special_ids[token] = token_id

    @classmethod
    def load(cls, path: str | Path) -> "OrionTokenizer":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        return cls(Tokenizer.from_file(str(path)))

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        ids = self.tokenizer.encode(text).ids

        if add_bos:
            ids.insert(0, self.special_ids["[BOS]"])

        if add_eos:
            ids.append(self.special_ids["[EOS]"])

        return ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def token_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(f"Unknown token: {token}")
        return token_id
