"""A small NumPy training loop that reuses the dataset and backprop modules."""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Dict, Mapping, Tuple

import numpy as np

from modules.backprop import forward_with_cache, train_step
from modules.dataset import create_next_token_sequences
from modules.prediction import PredictionResult, predict_next_token


@dataclass(frozen=True)
class TrainingResult:
    """Epoch metrics and before/after comparisons from one training run."""

    parameters: Dict[str, np.ndarray]
    loss_history: Tuple[float, ...]
    parameter_change_norms: Dict[str, float]
    initial_prediction: PredictionResult
    final_prediction: PredictionResult
    training_examples: int


def predict_with_parameters(
    input_ids: np.ndarray,
    parameters: Dict[str, np.ndarray],
    vocabulary: Mapping[str, int] = None,
    top_k: int = 5,
) -> PredictionResult:
    """Use the final position of a parameterized forward pass to predict a token."""
    _, cache = forward_with_cache(input_ids, parameters)
    vocabulary_size = parameters["output_bias"].size
    if vocabulary is None:
        # Numeric labels allow inspection even when a caller only has token IDs.
        vocabulary = {f"<token_{token_id}>": token_id for token_id in range(vocabulary_size)}
    elif hasattr(vocabulary, "token_to_id"):
        vocabulary = vocabulary.token_to_id
    return predict_next_token(
        cache.block_output[-1],
        parameters["output_weights"],
        vocabulary,
        top_k=top_k,
        output_bias=parameters["output_bias"],
    )


def train_model(
    token_ids: np.ndarray,
    parameters: Dict[str, np.ndarray],
    context_length: int,
    epochs: int = 10,
    learning_rate: float = 0.01,
    batch_size: int = 1,
    seed: int = 0,
    shuffle: bool = True,
    vocabulary: Mapping[str, int] = None,
    probe_input_ids: np.ndarray = None,
    top_k: int = 5,
    on_epoch_end: Callable[[int, int, float], None] = None,
) -> TrainingResult:
    """Train on sliding next-token windows, recording mean loss per epoch.

    Parameters are updated in place through ``modules.backprop.train_step``.
    The function stores no global state, so identical initial parameters and
    options produce the same updates when the seed and shuffle setting match.
    """
    if not isinstance(epochs, (int, np.integer)) or epochs <= 0:
        raise ValueError("epochs는 1 이상의 정수여야 합니다.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size는 1 이상의 정수여야 합니다.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate는 0보다 큰 유한한 값이어야 합니다.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed는 정수여야 합니다.")

    inputs, targets = create_next_token_sequences(token_ids, context_length)
    if len(inputs) == 0:
        raise ValueError("학습 예제가 없습니다. context_length보다 토큰이 충분히 필요합니다.")
    if len(parameters["output_bias"]) != parameters["embedding"].shape[0]:
        raise ValueError("출력 어휘 크기와 임베딩 어휘 크기가 일치해야 합니다.")
    if vocabulary is not None and len(vocabulary) != parameters["output_bias"].size:
        raise ValueError("vocabulary 크기와 모델 출력 어휘 크기가 일치해야 합니다.")

    if probe_input_ids is None:
        probe = inputs[0].copy()
    else:
        probe = np.asarray(probe_input_ids)
        if probe.ndim != 1 or probe.size == 0:
            raise ValueError("probe_input_ids는 비어 있지 않은 1차원 시퀀스여야 합니다.")

    parameter_snapshot = {name: value.copy() for name, value in parameters.items()}
    initial_prediction = predict_with_parameters(probe, parameters, vocabulary, top_k)
    rng = np.random.default_rng(seed)
    epoch_losses = []

    for epoch_index in range(epochs):
        order = rng.permutation(len(inputs)) if shuffle else np.arange(len(inputs))
        weighted_loss = 0.0
        seen_examples = 0
        for start in range(0, len(order), batch_size):
            batch_indices = order[start:start + batch_size]
            batch_inputs = inputs[batch_indices]
            batch_targets = targets[batch_indices]
            batch_loss, _, _ = train_step(
                batch_inputs, batch_targets, parameters, learning_rate=learning_rate
            )
            count = len(batch_indices)
            weighted_loss += batch_loss * count
            seen_examples += count
        epoch_loss = weighted_loss / seen_examples
        epoch_losses.append(epoch_loss)
        if on_epoch_end is not None:
            on_epoch_end(epoch_index + 1, epochs, epoch_loss)

    parameter_change_norms = {
        name: float(np.linalg.norm(parameters[name] - before))
        for name, before in parameter_snapshot.items()
    }
    final_prediction = predict_with_parameters(probe, parameters, vocabulary, top_k)
    return TrainingResult(
        parameters=parameters,
        loss_history=tuple(epoch_losses),
        parameter_change_norms=parameter_change_norms,
        initial_prediction=initial_prediction,
        final_prediction=final_prediction,
        training_examples=len(inputs),
    )


def save_parameters(parameters: Dict[str, np.ndarray], path: str) -> Path:
    """Save named NumPy arrays in a compressed NPZ file (no pickle required)."""
    if not parameters:
        raise ValueError("저장할 매개변수가 없습니다.")
    destination = Path(path)
    if destination.suffix.lower() != ".npz":
        destination = Path(f"{destination}.npz")
    arrays = {}
    for name, value in parameters.items():
        array = np.asarray(value)
        if not name.isidentifier() or array.dtype.hasobject:
            raise ValueError("매개변수 이름은 식별자여야 하며 object 배열은 저장할 수 없습니다.")
        arrays[name] = array
    with destination.open("wb") as file:
        np.savez_compressed(file, **arrays)
    return destination


def load_parameters(path: str) -> Dict[str, np.ndarray]:
    """Load a saved parameter dictionary without enabling pickle deserialization."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def save_checkpoint(
    parameters: Dict[str, np.ndarray],
    vocabulary: Mapping[str, int],
    path: str,
) -> Tuple[Path, Path]:
    """Save parameters plus the ordered vocabulary needed to interpret logits."""
    vocabulary_size = parameters["output_bias"].size
    if len(vocabulary) != vocabulary_size:
        raise ValueError("어휘 크기와 모델 출력 크기가 일치해야 합니다.")
    token_by_id = {}
    for token, token_id in vocabulary.items():
        if not isinstance(token, str) or not isinstance(token_id, (int, np.integer)):
            raise ValueError("어휘는 문자열 토큰과 정수 ID로 구성되어야 합니다.")
        if token_id < 0 or token_id >= vocabulary_size or token_id in token_by_id:
            raise ValueError("어휘 ID는 중복 없는 연속 정수여야 합니다.")
        token_by_id[int(token_id)] = token
    if set(token_by_id) != set(range(vocabulary_size)):
        raise ValueError("어휘 ID는 0부터 시작해 연속되어야 합니다.")

    parameter_path = save_parameters(parameters, path)
    vocabulary_path = parameter_path.with_suffix(".json")
    with vocabulary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {"tokens": [token_by_id[index] for index in range(vocabulary_size)]},
            file,
            ensure_ascii=False,
            indent=2,
        )
    return parameter_path, vocabulary_path


def load_checkpoint(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Load model arrays and rebuild their token-to-ID mapping."""
    parameter_path = Path(path)
    if parameter_path.suffix.lower() != ".npz":
        parameter_path = Path(f"{parameter_path}.npz")
    vocabulary_path = parameter_path.with_suffix(".json")
    parameters = load_parameters(parameter_path)
    with vocabulary_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    tokens = metadata.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
        raise ValueError("체크포인트의 어휘 정보가 올바르지 않습니다.")
    if len(tokens) != parameters["output_bias"].size or len(set(tokens)) != len(tokens):
        raise ValueError("체크포인트 어휘와 출력층 크기가 일치하지 않습니다.")
    return parameters, {token: token_id for token_id, token in enumerate(tokens)}
