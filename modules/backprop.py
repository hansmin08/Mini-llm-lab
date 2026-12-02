"""Manual NumPy backpropagation for the educational decoder model.

This module adds a trainable path without changing the existing stage 1-5
forward APIs. Parameters are ordinary NumPy arrays held in one dictionary;
forward caches store values needed by the backward pass.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from modules.embedding import create_embedding_matrix
from modules.loss import cross_entropy_with_gradients
from modules.prediction import create_output_layer
from modules.self_attention import scaled_dot_product_attention
from modules.transformer import gelu, layer_norm, sinusoidal_positional_encoding


@dataclass(frozen=True)
class LayerNormCache:
    normalized: np.ndarray
    inverse_std: np.ndarray
    gamma: np.ndarray
    output: np.ndarray


@dataclass(frozen=True)
class AttentionCache:
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    weights: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class ModelCache:
    """Forward intermediates required to propagate gradients through the model."""

    token_ids: np.ndarray
    input_with_position: np.ndarray
    layer_norm_1: LayerNormCache
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    attention: AttentionCache
    attention_output: np.ndarray
    after_attention_residual: np.ndarray
    layer_norm_2: LayerNormCache
    ffn_pre_activation: np.ndarray
    ffn_hidden: np.ndarray
    ffn_output: np.ndarray
    block_output: np.ndarray


def initialize_parameters(
    vocabulary_size: int,
    model_dim: int,
    hidden_dim: int = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Create all trainable parameters for one single-head decoder block.

    Positional encodings are fixed sinusoidal values and therefore are not
    trainable parameters. All other arrays are returned by name for SGD.
    """
    if vocabulary_size <= 0 or model_dim <= 0:
        raise ValueError("vocabulary_size와 model_dim은 1 이상이어야 합니다.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed는 정수여야 합니다.")
    if hidden_dim is None:
        hidden_dim = 4 * model_dim
    if not isinstance(hidden_dim, (int, np.integer)) or hidden_dim <= 0:
        raise ValueError("hidden_dim은 1 이상의 정수여야 합니다.")

    # Keep the same initialization scales and shapes as the stage 2-5 modules.
    embedding = create_embedding_matrix(vocabulary_size, model_dim, seed=int(seed))
    rng = np.random.default_rng(seed)
    model_scale = 1.0 / np.sqrt(model_dim)
    query_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    key_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    value_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    ffn_weights_in = rng.normal(0.0, model_scale, (model_dim, hidden_dim))
    ffn_weights_out = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, model_dim))
    output_weights, output_bias = create_output_layer(
        model_dim, vocabulary_size, seed=int(seed) + 1
    )

    return {
        "embedding": embedding,
        "ln1_gamma": np.ones(model_dim),
        "ln1_beta": np.zeros(model_dim),
        "query_weights": query_weights,
        "key_weights": key_weights,
        "value_weights": value_weights,
        "ln2_gamma": np.ones(model_dim),
        "ln2_beta": np.zeros(model_dim),
        "ffn_weights_in": ffn_weights_in,
        "ffn_bias_in": np.zeros(hidden_dim),
        "ffn_weights_out": ffn_weights_out,
        "ffn_bias_out": np.zeros(model_dim),
        "output_weights": output_weights,
        "output_bias": output_bias,
    }


def layer_norm_forward(
    values: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    epsilon: float = 1e-5,
) -> Tuple[np.ndarray, LayerNormCache]:
    """Layer-normalize each row and cache normalized values and scale factors."""
    values = np.asarray(values, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("LayerNorm 입력은 (위치 수, 차원)의 2차원 배열이어야 합니다.")
    if gamma.shape != (values.shape[1],) or beta.shape != (values.shape[1],):
        raise ValueError("gamma와 beta는 입력 차원 크기의 벡터여야 합니다.")
    if epsilon <= 0:
        raise ValueError("epsilon은 0보다 커야 합니다.")

    mean = np.mean(values, axis=-1, keepdims=True)
    variance = np.mean((values - mean) ** 2, axis=-1, keepdims=True)
    inverse_std = 1.0 / np.sqrt(variance + epsilon)
    normalized = layer_norm(values, epsilon=epsilon)
    output = normalized * gamma + beta
    return output, LayerNormCache(normalized, inverse_std, gamma, output)


def layer_norm_backward(
    output_gradient: np.ndarray, cache: LayerNormCache
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return gradients for LayerNorm input, gamma, and beta."""
    output_gradient = np.asarray(output_gradient, dtype=float)
    normalized = cache.normalized
    if output_gradient.shape != normalized.shape:
        raise ValueError("LayerNorm gradient와 forward 입력의 모양이 일치해야 합니다.")

    gamma_gradient = np.sum(output_gradient * normalized, axis=0)
    beta_gradient = np.sum(output_gradient, axis=0)
    normalized_gradient = output_gradient * cache.gamma
    feature_count = normalized.shape[1]
    input_gradient = (cache.inverse_std / feature_count) * (
        feature_count * normalized_gradient
        - np.sum(normalized_gradient, axis=-1, keepdims=True)
        - normalized * np.sum(normalized_gradient * normalized, axis=-1, keepdims=True)
    )
    return input_gradient, gamma_gradient, beta_gradient


def gelu_backward(output_gradient: np.ndarray, pre_activation: np.ndarray) -> np.ndarray:
    """Differentiate the same tanh-approximate GELU used by the forward module."""
    output_gradient = np.asarray(output_gradient, dtype=float)
    pre_activation = np.asarray(pre_activation, dtype=float)
    if output_gradient.shape != pre_activation.shape:
        raise ValueError("GELU gradient와 입력의 모양이 일치해야 합니다.")

    coefficient = np.sqrt(2.0 / np.pi)
    inner = coefficient * (pre_activation + 0.044715 * pre_activation**3)
    tanh_inner = np.tanh(inner)
    inner_gradient = coefficient * (1.0 + 3.0 * 0.044715 * pre_activation**2)
    derivative = (
        0.5 * (1.0 + tanh_inner)
        + 0.5 * pre_activation * (1.0 - tanh_inner**2) * inner_gradient
    )
    return output_gradient * derivative


def attention_forward(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    mask: np.ndarray = None,
) -> Tuple[np.ndarray, AttentionCache]:
    """Run the existing scaled dot-product forward operation and save its cache."""
    output, weights = scaled_dot_product_attention(query, key, value, mask=mask)
    if mask is None:
        mask = np.ones(weights.shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    cache = AttentionCache(
        np.asarray(query, dtype=float),
        np.asarray(key, dtype=float),
        np.asarray(value, dtype=float),
        weights,
        mask,
    )
    return output, cache


def attention_backward(
    output_gradient: np.ndarray, cache: AttentionCache
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backpropagate through weighted values, masked softmax, and QK dot products."""
    output_gradient = np.asarray(output_gradient, dtype=float)
    query, key, value, weights, mask = (
        cache.query, cache.key, cache.value, cache.weights, cache.mask
    )
    expected_shape = (query.shape[0], value.shape[1])
    if output_gradient.shape != expected_shape:
        raise ValueError("Attention output gradient의 모양이 맞지 않습니다.")

    # Output = weights @ V
    weights_gradient = output_gradient @ value.T
    value_gradient = weights.T @ output_gradient

    # Softmax Jacobian-vector product, then account for the scaled Q @ K.T.
    score_gradient = weights * (
        weights_gradient - np.sum(weights_gradient * weights, axis=-1, keepdims=True)
    )
    score_gradient = np.where(mask, score_gradient, 0.0)
    scale = np.sqrt(key.shape[1])
    query_gradient = (score_gradient @ key) / scale
    key_gradient = (score_gradient.T @ query) / scale
    return query_gradient, key_gradient, value_gradient


def forward_with_cache(
    token_ids: np.ndarray, parameters: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, ModelCache]:
    """Run embedding → causal decoder block → vocabulary logits."""
    token_ids = np.asarray(token_ids)
    if token_ids.ndim != 1 or token_ids.size == 0:
        raise ValueError("token_ids는 비어 있지 않은 1차원 시퀀스여야 합니다.")
    if not np.issubdtype(token_ids.dtype, np.integer):
        raise TypeError("token_ids는 정수 ID여야 합니다.")
    token_ids = token_ids.astype(int, copy=False)
    embedding = parameters["embedding"]
    if np.any(token_ids < 0) or np.any(token_ids >= embedding.shape[0]):
        raise ValueError("token ID가 임베딩 행렬 범위를 벗어났습니다.")

    embedded = embedding[token_ids]
    positional = sinusoidal_positional_encoding(len(token_ids), embedded.shape[1])
    input_with_position = embedded + positional
    normalized_1, ln1_cache = layer_norm_forward(
        input_with_position, parameters["ln1_gamma"], parameters["ln1_beta"]
    )
    query = normalized_1 @ parameters["query_weights"]
    key = normalized_1 @ parameters["key_weights"]
    value = normalized_1 @ parameters["value_weights"]
    causal_mask = np.tril(np.ones((len(token_ids), len(token_ids)), dtype=bool))
    attention_output, attention_cache = attention_forward(query, key, value, causal_mask)
    after_attention_residual = input_with_position + attention_output

    normalized_2, ln2_cache = layer_norm_forward(
        after_attention_residual, parameters["ln2_gamma"], parameters["ln2_beta"]
    )
    ffn_pre_activation = normalized_2 @ parameters["ffn_weights_in"] + parameters["ffn_bias_in"]
    ffn_hidden = gelu(ffn_pre_activation)
    ffn_output = ffn_hidden @ parameters["ffn_weights_out"] + parameters["ffn_bias_out"]
    block_output = after_attention_residual + ffn_output
    logits = block_output @ parameters["output_weights"] + parameters["output_bias"]

    cache = ModelCache(
        token_ids=token_ids,
        input_with_position=input_with_position,
        layer_norm_1=ln1_cache,
        query=query,
        key=key,
        value=value,
        attention=attention_cache,
        attention_output=attention_output,
        after_attention_residual=after_attention_residual,
        layer_norm_2=ln2_cache,
        ffn_pre_activation=ffn_pre_activation,
        ffn_hidden=ffn_hidden,
        ffn_output=ffn_output,
        block_output=block_output,
    )
    return logits, cache


def backward_from_logits(
    logits_gradient: np.ndarray,
    cache: ModelCache,
    parameters: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Propagate logits gradients to every trainable embedding/block/output array."""
    logits_gradient = np.asarray(logits_gradient, dtype=float)
    if logits_gradient.shape != (len(cache.token_ids), parameters["output_bias"].size):
        raise ValueError("logits_gradient의 모양이 모델 출력과 일치해야 합니다.")

    gradients: Dict[str, np.ndarray] = {}
    # Vocabulary output layer.
    gradients["output_weights"] = cache.block_output.T @ logits_gradient
    gradients["output_bias"] = np.sum(logits_gradient, axis=0)
    block_gradient = logits_gradient @ parameters["output_weights"].T

    # Final residual and position-wise feed-forward network.
    residual_2_gradient = block_gradient.copy()
    ffn_output_gradient = block_gradient
    gradients["ffn_weights_out"] = cache.ffn_hidden.T @ ffn_output_gradient
    gradients["ffn_bias_out"] = np.sum(ffn_output_gradient, axis=0)
    ffn_hidden_gradient = ffn_output_gradient @ parameters["ffn_weights_out"].T
    ffn_pre_gradient = gelu_backward(ffn_hidden_gradient, cache.ffn_pre_activation)
    normalized_2 = cache.layer_norm_2.output
    gradients["ffn_weights_in"] = normalized_2.T @ ffn_pre_gradient
    gradients["ffn_bias_in"] = np.sum(ffn_pre_gradient, axis=0)
    normalized_2_gradient = ffn_pre_gradient @ parameters["ffn_weights_in"].T
    residual_1_from_ffn, gradients["ln2_gamma"], gradients["ln2_beta"] = layer_norm_backward(
        normalized_2_gradient, cache.layer_norm_2
    )
    residual_1_gradient = residual_2_gradient + residual_1_from_ffn

    # First residual, causal self-attention, and Q/K/V linear projections.
    input_gradient = residual_1_gradient.copy()
    query_gradient, key_gradient, value_gradient = attention_backward(
        residual_1_gradient, cache.attention
    )
    normalized_1 = cache.layer_norm_1.output
    gradients["query_weights"] = normalized_1.T @ query_gradient
    gradients["key_weights"] = normalized_1.T @ key_gradient
    gradients["value_weights"] = normalized_1.T @ value_gradient
    normalized_1_gradient = (
        query_gradient @ parameters["query_weights"].T
        + key_gradient @ parameters["key_weights"].T
        + value_gradient @ parameters["value_weights"].T
    )
    input_gradient_from_attention, gradients["ln1_gamma"], gradients["ln1_beta"] = layer_norm_backward(
        normalized_1_gradient, cache.layer_norm_1
    )
    input_gradient += input_gradient_from_attention

    # Embedding lookup can repeat IDs; add gradients into the matching rows.
    gradients["embedding"] = np.zeros_like(parameters["embedding"])
    np.add.at(gradients["embedding"], cache.token_ids, input_gradient)
    return gradients


def sgd_update(
    parameters: Dict[str, np.ndarray],
    gradients: Dict[str, np.ndarray],
    learning_rate: float,
) -> None:
    """Apply one in-place SGD update after validating all arrays."""
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate는 0보다 큰 유한한 값이어야 합니다.")
    if set(parameters) != set(gradients):
        raise ValueError("parameters와 gradients의 키가 일치해야 합니다.")
    gradient_arrays = {}
    for name, parameter in parameters.items():
        gradient = np.asarray(gradients[name], dtype=float)
        if gradient.shape != parameter.shape:
            raise ValueError(f"{name} gradient의 모양이 매개변수와 다릅니다.")
        if not np.all(np.isfinite(gradient)):
            raise ValueError(f"{name} gradient에 유한하지 않은 값이 있습니다.")
        gradient_arrays[name] = gradient
    for name in parameters:
        parameters[name] -= learning_rate * gradient_arrays[name]


def train_step(
    input_ids: np.ndarray,
    target_ids: np.ndarray,
    parameters: Dict[str, np.ndarray],
    learning_rate: float = 0.01,
) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
    """Run one sequence or a batch: forward, mean loss, backward, and one SGD step.

    Batched rows share a context length. Each row is forwarded with the existing
    sequence API, then gradients are summed; cross-entropy already scales them
    by the number of target positions in the whole batch.
    """
    input_ids = np.asarray(input_ids)
    if input_ids.ndim == 1:
        logits, cache = forward_with_cache(input_ids, parameters)
        loss, logits_gradient = cross_entropy_with_gradients(logits, target_ids)
        gradients = backward_from_logits(logits_gradient, cache, parameters)
    elif input_ids.ndim == 2 and input_ids.shape[0] > 0 and input_ids.shape[1] > 0:
        batch_logits = []
        caches = []
        for row in input_ids:
            row_logits, row_cache = forward_with_cache(row, parameters)
            batch_logits.append(row_logits)
            caches.append(row_cache)
        logits = np.stack(batch_logits)
        loss, logits_gradient = cross_entropy_with_gradients(logits, target_ids)
        gradients = {name: np.zeros_like(value) for name, value in parameters.items()}
        for row_gradient, row_cache in zip(logits_gradient, caches):
            row_parameter_gradients = backward_from_logits(row_gradient, row_cache, parameters)
            for name in gradients:
                gradients[name] += row_parameter_gradients[name]
    else:
        raise ValueError("input_ids는 비어 있지 않은 1차원 시퀀스 또는 2차원 배치여야 합니다.")

    sgd_update(parameters, gradients, learning_rate)
    return loss, logits, gradients
