"""Educational decoder-only Transformer block implemented with NumPy."""
from dataclasses import dataclass

import numpy as np

from modules.self_attention import scaled_dot_product_attention


@dataclass(frozen=True)
class TransformerBlockResult:
    """Intermediate values for displaying and checking the block's math."""

    positional_encoding: np.ndarray
    input_with_position: np.ndarray
    causal_mask: np.ndarray
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    attention_weights: np.ndarray
    attention_output: np.ndarray
    after_attention_residual: np.ndarray
    normalized_for_ffn: np.ndarray
    ffn_hidden: np.ndarray
    ffn_output: np.ndarray
    output: np.ndarray


def sinusoidal_positional_encoding(sequence_length: int, model_dim: int) -> np.ndarray:
    """Build the classic sine/cosine position signal, including odd dimensions."""
    if sequence_length <= 0 or model_dim <= 0:
        raise ValueError("sequence_length와 model_dim은 1 이상이어야 합니다.")

    positions = np.arange(sequence_length, dtype=float)[:, np.newaxis]
    dimensions = np.arange(model_dim, dtype=float)[np.newaxis, :]
    rates = np.power(10000.0, (2 * np.floor(dimensions / 2)) / model_dim)
    angles = positions / rates
    # Even dimensions use sine and odd dimensions use cosine.
    encoding = np.where((dimensions.astype(int) % 2) == 0, np.sin(angles), np.cos(angles))
    return encoding


def layer_norm(values: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """Normalize each token vector across its feature dimension."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("LayerNorm 입력은 (위치 수, 차원)의 2차원 배열이어야 합니다.")
    if epsilon <= 0:
        raise ValueError("epsilon은 0보다 커야 합니다.")
    mean = np.mean(values, axis=-1, keepdims=True)
    variance = np.mean((values - mean) ** 2, axis=-1, keepdims=True)
    return (values - mean) / np.sqrt(variance + epsilon)


def gelu(values: np.ndarray) -> np.ndarray:
    """GELU activation using the common tanh approximation."""
    values = np.asarray(values, dtype=float)
    coefficient = np.sqrt(2.0 / np.pi)
    return 0.5 * values * (1.0 + np.tanh(coefficient * (values + 0.044715 * values**3)))


def decoder_transformer_block(
    embeddings: np.ndarray, seed: int = 42, hidden_dim: int = None
) -> TransformerBlockResult:
    """Run one pre-LayerNorm, single-head GPT-style decoder block.

    Projection and feed-forward weights use a fixed random seed for a repeatable
    demonstration. A causal mask blocks future positions. This is not trained.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("embeddings는 비어 있지 않은 2차원 행렬이어야 합니다.")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings에는 유한한 숫자만 사용할 수 있습니다.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed는 정수여야 합니다.")

    sequence_length, model_dim = embeddings.shape
    if hidden_dim is None:
        hidden_dim = 4 * model_dim
    if not isinstance(hidden_dim, (int, np.integer)) or hidden_dim <= 0:
        raise ValueError("hidden_dim은 1 이상의 정수여야 합니다.")

    # Position is added so identical token vectors at different locations can differ.
    positional_encoding = sinusoidal_positional_encoding(sequence_length, model_dim)
    x = embeddings + positional_encoding

    rng = np.random.default_rng(seed)
    model_scale = 1.0 / np.sqrt(model_dim)
    query_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    key_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    value_weights = rng.normal(0.0, model_scale, (model_dim, model_dim))
    ffn_weights_in = rng.normal(0.0, model_scale, (model_dim, hidden_dim))
    ffn_weights_out = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, model_dim))
    ffn_bias_in = np.zeros(hidden_dim)
    ffn_bias_out = np.zeros(model_dim)

    # GPT-style pre-LayerNorm: normalize each position before attention.
    normalized_for_attention = layer_norm(x)
    query = normalized_for_attention @ query_weights
    key = normalized_for_attention @ key_weights
    value = normalized_for_attention @ value_weights

    # Lower triangle: position i can read positions 0..i, never positions > i.
    causal_mask = np.tril(np.ones((sequence_length, sequence_length), dtype=bool))
    attention_output, attention_weights = scaled_dot_product_attention(
        query, key, value, mask=causal_mask
    )
    after_attention_residual = x + attention_output

    # Position-wise MLP expands the features, applies GELU, then projects back.
    normalized_for_ffn = layer_norm(after_attention_residual)
    ffn_hidden = gelu(normalized_for_ffn @ ffn_weights_in + ffn_bias_in)
    ffn_output = ffn_hidden @ ffn_weights_out + ffn_bias_out
    output = after_attention_residual + ffn_output

    return TransformerBlockResult(
        positional_encoding=positional_encoding,
        input_with_position=x,
        causal_mask=causal_mask,
        query=query,
        key=key,
        value=value,
        attention_weights=attention_weights,
        attention_output=attention_output,
        after_attention_residual=after_attention_residual,
        normalized_for_ffn=normalized_for_ffn,
        ffn_hidden=ffn_hidden,
        ffn_output=ffn_output,
        output=output,
    )
