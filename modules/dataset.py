"""Fixed-vocabulary text encoding and next-token training examples."""
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from modules.tokenizer import tokenize


UNK_TOKEN = "<unk>"
_CLOSING_PUNCTUATION = set(".,!?;:%)]}»”’…")
_OPENING_PUNCTUATION = set("([{«“¿¡")


class Vocabulary:
    """A fixed token-to-ID mapping with an explicit unknown-token entry."""

    def __init__(self, tokens: Iterable[str], unk_token: str = UNK_TOKEN):
        if not isinstance(unk_token, str) or not unk_token:
            raise ValueError("unk_token은 비어 있지 않은 문자열이어야 합니다.")
        ordered_tokens = [unk_token]
        known = {unk_token}
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError("어휘 토큰은 문자열이어야 합니다.")
            if token not in known:
                known.add(token)
                ordered_tokens.append(token)

        self.unk_token = unk_token
        self.unk_id = 0
        self.id_to_token = tuple(ordered_tokens)
        self.token_to_id = {token: token_id for token_id, token in enumerate(ordered_tokens)}

    @classmethod
    def from_texts(cls, texts: Iterable[str], unk_token: str = UNK_TOKEN) -> "Vocabulary":
        """Build vocabulary once from corpus text, preserving first-seen order."""
        tokens: List[str] = []
        for text in texts:
            tokens.extend(tokenize(text))
        return cls(tokens, unk_token=unk_token)

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode_tokens(self, tokens: Iterable[str], unknown: str = "unk") -> List[int]:
        """Map tokens to IDs; unknown='unk' maps them to <unk>, 'error' raises."""
        if unknown not in {"unk", "error"}:
            raise ValueError("unknown은 'unk' 또는 'error'여야 합니다.")
        encoded = []
        for token in tokens:
            token_id = self.token_to_id.get(token)
            if token_id is None:
                if unknown == "error":
                    raise ValueError(f"어휘에 없는 토큰입니다: {token!r}")
                token_id = self.unk_id
            encoded.append(token_id)
        return encoded

    def encode_text(self, text: str, unknown: str = "unk") -> List[int]:
        """Tokenize and encode one sentence using this already-fixed vocabulary."""
        return self.encode_tokens(tokenize(text), unknown=unknown)

    def decode_ids(self, token_ids: Iterable[int]) -> List[str]:
        """Convert IDs back to tokens, including the visible <unk> marker."""
        decoded = []
        for token_id in token_ids:
            if not isinstance(token_id, (int, np.integer)):
                raise TypeError("토큰 ID는 정수여야 합니다.")
            if token_id < 0 or token_id >= len(self.id_to_token):
                raise ValueError(f"범위를 벗어난 토큰 ID입니다: {token_id}")
            decoded.append(self.id_to_token[int(token_id)])
        return decoded

    def decode_text(self, token_ids: Iterable[int]) -> str:
        """Join decoded tokens into readable text (original whitespace is lost)."""
        tokens = self.decode_ids(token_ids)
        text = ""
        for token in tokens:
            if not text:
                text = token
            elif token in _CLOSING_PUNCTUATION:
                text += token
            elif text[-1] in _OPENING_PUNCTUATION:
                text += token
            else:
                text += " " + token
        return text


def build_vocabulary(texts: Iterable[str], unk_token: str = UNK_TOKEN) -> Vocabulary:
    """Convenience function to create one fixed vocabulary from corpus sentences."""
    return Vocabulary.from_texts(texts, unk_token=unk_token)


def create_next_token_sequences(
    token_ids: Sequence[int], context_length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding input/target windows where targets are shifted by one token.

    For IDs [a, b, c, d] and context_length 2, this returns
    inputs [[a, b], [b, c]] and targets [[b, c], [c, d]].
    """
    if not isinstance(context_length, (int, np.integer)) or context_length <= 0:
        raise ValueError("context_length는 1 이상의 정수여야 합니다.")
    ids = np.asarray(token_ids)
    # An empty Python list defaults to float dtype even though it contains no non-integer IDs.
    if ids.size == 0:
        ids = ids.astype(np.int64)
    if ids.ndim != 1:
        raise ValueError("token_ids는 1차원 시퀀스여야 합니다.")
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError("token_ids는 정수 ID로 구성되어야 합니다.")

    number_of_windows = max(0, len(ids) - context_length)
    if number_of_windows == 0:
        empty = np.empty((0, context_length), dtype=ids.dtype)
        return empty.copy(), empty

    inputs = np.stack([ids[start:start + context_length] for start in range(number_of_windows)])
    targets = np.stack([
        ids[start + 1:start + context_length + 1]
        for start in range(number_of_windows)
    ])
    return inputs, targets
