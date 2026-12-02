"""NumPy output projection and next-token prediction helpers."""
from dataclasses import dataclass
from typing import Mapping, Tuple

import numpy as np

from modules.self_attention import softmax


@dataclass(frozen=True)
class PredictionResult:
    """Vocabulary scores and the highest-probability next-token candidates."""

    logits: np.ndarray
    probabilities: np.ndarray
    top_indices: np.ndarray
    top_tokens: Tuple[str, ...]


def create_output_layer(
    model_dim: int, vocabulary_size: int, seed: int = 314
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a reproducible random linear output projection and zero bias.

    The matrix shape is (model_dim, vocabulary_size); each output column
    corresponds to one token ID in the vocabulary.
    """
    if not isinstance(model_dim, (int, np.integer)) or model_dim <= 0:
        raise ValueError("model_dim은 1 이상의 정수여야 합니다.")
    if not isinstance(vocabulary_size, (int, np.integer)) or vocabulary_size <= 0:
        raise ValueError("vocabulary_size는 1 이상의 정수여야 합니다.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed는 정수여야 합니다.")

    rng = np.random.default_rng(seed)
    weights = rng.normal(
        0.0, 1.0 / np.sqrt(model_dim), (model_dim, vocabulary_size)
    )
    bias = np.zeros(vocabulary_size, dtype=float)
    return weights, bias


def predict_next_token(
    hidden_state: np.ndarray,
    output_weights: np.ndarray,
    vocabulary: Mapping[str, int],
    top_k: int = 5,
    output_bias: np.ndarray = None,
) -> PredictionResult:
    """Project the final hidden state to vocabulary logits, then rank tokens.

    Softmax is applied through the numerically stable shared implementation.
    If top_k is larger than the vocabulary, all vocabulary entries are returned.
    """
    hidden_state = np.asarray(hidden_state, dtype=float)
    output_weights = np.asarray(output_weights, dtype=float)
    if hidden_state.ndim != 1 or hidden_state.size == 0:
        raise ValueError("hidden_state는 비어 있지 않은 1차원 벡터여야 합니다.")
    if output_weights.ndim != 2 or output_weights.shape[0] != hidden_state.size:
        raise ValueError("output_weights의 첫 번째 차원은 hidden_state 크기와 같아야 합니다.")
    if not np.all(np.isfinite(hidden_state)) or not np.all(np.isfinite(output_weights)):
        raise ValueError("입력 벡터와 가중치에는 유한한 숫자만 사용할 수 있습니다.")
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k는 1 이상의 정수여야 합니다.")

    vocabulary_size = output_weights.shape[1]
    if vocabulary_size == 0 or len(vocabulary) != vocabulary_size:
        raise ValueError("어휘 크기와 output_weights의 출력 크기가 일치해야 합니다.")
    token_by_id = {}
    for token, token_id in vocabulary.items():
        if not isinstance(token_id, (int, np.integer)) or not 0 <= token_id < vocabulary_size:
            raise ValueError("어휘 ID는 0부터 시작하는 연속된 정수여야 합니다.")
        if token_id in token_by_id:
            raise ValueError("어휘 ID는 중복될 수 없습니다.")
        token_by_id[token_id] = token
    if set(token_by_id) != set(range(vocabulary_size)):
        raise ValueError("어휘 ID는 0부터 vocabulary_size-1까지 연속되어야 합니다.")

    if output_bias is None:
        output_bias = np.zeros(vocabulary_size, dtype=float)
    else:
        output_bias = np.asarray(output_bias, dtype=float)
        if output_bias.shape != (vocabulary_size,):
            raise ValueError("output_bias의 크기는 vocabulary_size와 같아야 합니다.")
        if not np.all(np.isfinite(output_bias)):
            raise ValueError("output_bias에는 유한한 숫자만 사용할 수 있습니다.")

    # Linear layer: one score (logit) for every token in the output vocabulary.
    logits = hidden_state @ output_weights + output_bias
    probabilities = softmax(logits)
    ranked_indices = np.argsort(-probabilities, kind="stable")[:min(top_k, vocabulary_size)]
    top_tokens = tuple(token_by_id[int(token_id)] for token_id in ranked_indices)
    return PredictionResult(logits, probabilities, ranked_indices, top_tokens)
