"""Stable NumPy softmax and next-token cross-entropy loss with gradients."""
import numpy as np

from modules.self_attention import softmax as _stable_softmax


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return stable probabilities by subtracting the maximum before exponentiation."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim == 0 or logits.shape[axis] == 0:
        raise ValueError("softmax 입력에는 비어 있지 않은 축이 필요합니다.")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits에는 유한한 숫자만 사용할 수 있습니다.")
    return _stable_softmax(logits, axis=axis)


def cross_entropy_with_gradients(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = None,
) -> tuple[float, np.ndarray]:
    """Return mean next-token cross-entropy and its gradient w.r.t. logits.

    ``logits`` has shape (..., vocabulary_size), while integer ``targets`` has
    shape logits.shape[:-1]. The returned gradient has the logits' shape and
    is averaged over non-ignored target positions.
    """
    logits = np.asarray(logits, dtype=float)
    targets = np.asarray(targets)
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError("logits는 (..., 어휘 크기)의 배열이어야 합니다.")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits에는 유한한 숫자만 사용할 수 있습니다.")
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets의 모양은 logits의 마지막 어휘 축을 제외한 모양이어야 합니다.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("targets는 정수 토큰 ID여야 합니다.")

    vocabulary_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocabulary_size)
    flat_targets = targets.reshape(-1).astype(int, copy=False)
    if ignore_index is None:
        valid = np.ones(flat_targets.shape, dtype=bool)
    else:
        valid = flat_targets != ignore_index
    if not np.any(valid):
        raise ValueError("손실을 계산할 유효한 target이 없습니다.")
    if np.any(flat_targets[valid] < 0) or np.any(flat_targets[valid] >= vocabulary_size):
        raise ValueError("target ID가 어휘 크기 범위를 벗어났습니다.")

    # Stable log-sum-exp avoids taking log of a probability rounded down to zero.
    row_max = np.max(flat_logits, axis=1, keepdims=True)
    log_normalizer = row_max[:, 0] + np.log(
        np.sum(np.exp(flat_logits - row_max), axis=1)
    )
    row_indices = np.arange(flat_targets.size)
    target_logits = flat_logits[row_indices[valid], flat_targets[valid]]
    mean_loss = float(np.mean(log_normalizer[valid] - target_logits))

    probabilities = softmax(flat_logits, axis=-1)
    gradients = probabilities
    gradients[row_indices[valid], flat_targets[valid]] -= 1.0
    gradients[~valid] = 0.0
    gradients /= np.count_nonzero(valid)
    return mean_loss, gradients.reshape(logits.shape)


def next_token_cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = None,
) -> tuple[float, np.ndarray]:
    """Named alias emphasizing that targets are the next-token IDs."""
    return cross_entropy_with_gradients(logits, targets, ignore_index=ignore_index)
