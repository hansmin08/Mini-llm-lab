"""A small NumPy implementation of single-head self-attention."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AttentionResult:
    """Intermediate tensors make each stage visible for learning and testing."""

    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    weights: np.ndarray
    output: np.ndarray


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Convert scores to probabilities; subtracting the max improves stability."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 0:
        raise ValueError("softmax 입력은 배열이어야 합니다.")
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    query: np.ndarray, key: np.ndarray, value: np.ndarray,
    mask: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return attention output and weights for Q, K, V matrices.

    Scores = Q K^T / sqrt(key_depth), weights = softmax(scores), output = weights V.
    An optional True/False mask marks which key positions each query may use.
    """
    query = np.asarray(query, dtype=float)
    key = np.asarray(key, dtype=float)
    value = np.asarray(value, dtype=float)
    if query.ndim != 2 or key.ndim != 2 or value.ndim != 2:
        raise ValueError("Q, K, V는 모두 2차원 행렬이어야 합니다.")
    if query.shape[1] == 0 or query.shape[1] != key.shape[1]:
        raise ValueError("Q와 K의 차원은 같고 1 이상이어야 합니다.")
    if query.shape[0] == 0 or key.shape[0] == 0:
        raise ValueError("Q와 K에는 최소 한 개의 위치가 필요합니다.")
    if value.shape[0] != key.shape[0]:
        raise ValueError("V의 위치 수는 K의 위치 수와 같아야 합니다.")

    # Dot products measure compatibility; sqrt(depth) keeps scores at a useful scale.
    scores = (query @ key.T) / np.sqrt(key.shape[1])
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != scores.shape:
            raise ValueError("mask의 모양은 Attention 점수 행렬과 같아야 합니다.")
        if np.any(~np.any(mask, axis=-1)):
            raise ValueError("각 Query에는 참고할 수 있는 Key가 최소 하나 있어야 합니다.")
        # Disallowed positions get zero probability after softmax.
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    # Each output is a weighted sum of the value vectors.
    output = weights @ value
    return output, weights


def self_attention(embeddings: np.ndarray, seed: int = 123) -> AttentionResult:
    """Project input vectors to Q/K/V, then apply single-head self-attention.

    This educational version uses random, fixed projection matrices and has no
    causal mask. Its attention weights are not trained language knowledge.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("embeddings는 비어 있지 않은 2차원 행렬이어야 합니다.")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings에는 유한한 숫자만 사용할 수 있습니다.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed는 정수여야 합니다.")

    # Real models learn these projection weights; here a fixed seed makes the demo repeatable.
    rng = np.random.default_rng(seed)
    dimension = embeddings.shape[1]
    scale = 1.0 / np.sqrt(dimension)
    query_weights = rng.normal(0.0, scale, (dimension, dimension))
    key_weights = rng.normal(0.0, scale, (dimension, dimension))
    value_weights = rng.normal(0.0, scale, (dimension, dimension))

    query = embeddings @ query_weights
    key = embeddings @ key_weights
    value = embeddings @ value_weights
    output, weights = scaled_dot_product_attention(query, key, value)
    return AttentionResult(query, key, value, weights, output)
