"""Byte-pair tokenizer shared by every chapter.

Two backends:

- default: the GPT-2 BPE table from tiktoken (50,257 tokens)
- custom: a BPE trained on the corpus itself, loaded from a JSON file saved
  by the HuggingFace `tokenizers` library (chapter 13 trains one at 8,192)

Both expose the same surface: encode, decode, vocab_size, eot_id.
"""

import os

import tiktoken

EOT = "<|endoftext|>"


class Tokenizer:
    def __init__(self, encoding_name: str = "gpt2", tokenizer_path: str | None = None):
        self.tokenizer_path = tokenizer_path
        if tokenizer_path:
            from tokenizers import Tokenizer as HFTokenizer

            self._hf = HFTokenizer.from_file(tokenizer_path)
            self._enc = None
            self.encoding_name = os.path.splitext(os.path.basename(tokenizer_path))[0]
            self._vocab_size = self._hf.get_vocab_size()
            eot = self._hf.token_to_id(EOT)
            self._eot_id = int(eot) if eot is not None else self._vocab_size - 1
        else:
            self._hf = None
            self.enc = tiktoken.get_encoding(encoding_name)
            self.encoding_name = encoding_name
            self._vocab_size = self.enc.n_vocab
            self._eot_id = self.enc.eot_token

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eot_id(self) -> int:
        return self._eot_id

    def encode(self, text: str) -> list[int]:
        if self._hf is None:
            return self.enc.encode(text, allowed_special={EOT})
        # A custom tokenizer was trained with EOT as a special token, so
        # split on it by hand and encode the surrounding prose.
        if EOT not in text:
            return self._hf.encode(text).ids
        pieces = text.split(EOT)
        ids: list[int] = []
        for i, piece in enumerate(pieces):
            if piece:
                ids.extend(self._hf.encode(piece).ids)
            if i < len(pieces) - 1:
                ids.append(self._eot_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        if self._hf is None:
            return self.enc.decode(ids)
        return self._hf.decode(ids, skip_special_tokens=False)
