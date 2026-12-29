"""Conversion of texts into rows of token ids of a fixed length.

Id 0 is padding, id 1 is an unknown word and the following ids are words sorted by frequency.
"""

import re
from collections import Counter

import numpy as np

PAD, UNKNOWN = 0, 1
_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def token_ids(texts, vocab_size: int, length: int) -> np.ndarray:
    tokenised = [words(text) for text in texts]
    counts = Counter(word for text in tokenised for word in text)
    ranked = sorted(counts, key=lambda word: (-counts[word], word))[: vocab_size - 2]
    vocabulary = {word: i + 2 for i, word in enumerate(ranked)}
    X = np.full((len(tokenised), length), PAD, dtype=np.float32)
    for row, text in enumerate(tokenised):
        ids = [vocabulary.get(word, UNKNOWN) for word in text[:length]]
        X[row, : len(ids)] = ids
    return X
