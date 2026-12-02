"""NumPy helpers for a small, reproducible, educational embedding table."""
from typing import Iterable

import numpy as np


def create_embedding_matrix(
    vocabulary_size: int, embedding_dim: int, seed: int = 42
) -> np.ndarray:
    """Create a random matrix whose row at token ID is that token's vector.

    The same dimensions and seed reproduce the same matrix. Values are random
    and have not been trained, so their directions have no language meaning.
    """
    if not isinstance(vocabulary_size, int) or vocabulary_size < 0:
        raise ValueError("vocabulary_size는 0 이상의 정수여야 합니다.")
    if not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError("embedding_dim은 1 이상의 정수여야 합니다.")
    if not isinstance(seed, int):
        raise ValueError("seed는 정수여야 합니다.")

    # Scale values so that larger vectors do not start with much larger norms.
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / np.sqrt(embedding_dim), (vocabulary_size, embedding_dim))


def lookup_embeddings(token_ids: Iterable[int], embedding_matrix: np.ndarray) -> np.ndarray:
    """Return one embedding vector for each token ID in the input sequence."""
    matrix = np.asarray(embedding_matrix)
    if matrix.ndim != 2:
        raise ValueError("embedding_matrix는 2차원 행렬이어야 합니다.")
    ids = np.asarray(list(token_ids), dtype=int)
    if ids.ndim != 1:
        raise ValueError("token_ids는 1차원 목록이어야 합니다.")
    if ids.size and (np.any(ids < 0) or np.any(ids >= matrix.shape[0])):
        raise ValueError("token ID가 임베딩 행렬의 범위를 벗어났습니다.")
    return matrix[ids]


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity, safely treating zero vectors as 0."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2:
        raise ValueError("vectors는 (항목 수, 차원)의 2차원 배열이어야 합니다.")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_lengths = np.where(lengths == 0, 1.0, lengths)
    normalized = vectors / safe_lengths
    similarities = normalized @ normalized.T
    # A zero vector has no direction, so define its similarity with all rows as 0.
    zero_rows = (lengths[:, 0] == 0)
    similarities[zero_rows, :] = 0.0
    similarities[:, zero_rows] = 0.0
    return similarities
