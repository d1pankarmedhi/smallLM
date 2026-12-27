"""Byte-pair tokenizer shared by every chapter (GPT-2 BPE via tiktoken)."""

import tiktoken


class Tokenizer:
    def __init__(self, encoding_name: str = "gpt2"):
        self.encoding_name = encoding_name
        self.enc = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    @property
    def eot_id(self) -> int:
        return self.enc.eot_token

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, allowed_special={"<|endoftext|>"})

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)
