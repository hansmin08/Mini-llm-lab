"""Tests for batching, reproducibility, and parameter persistence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.backprop import initialize_parameters
from modules.training import (
    load_checkpoint,
    load_parameters,
    predict_with_parameters,
    save_checkpoint,
    save_parameters,
    train_model,
)


class TrainingLoopTests(unittest.TestCase):
    def setUp(self):
        # Most context windows teach the same next token, giving a clear small-data loss signal.
        self.token_ids = np.array([0] + [1] * 23, dtype=int)
        self.vocabulary = {"A": 0, "B": 1}

    def test_small_dataset_loss_decreases_and_predictions_change(self):
        parameters = initialize_parameters(vocabulary_size=2, model_dim=4, hidden_dim=8, seed=2)
        initial_parameters = {name: value.copy() for name, value in parameters.items()}
        before_prediction = predict_with_parameters(
            [0], parameters, vocabulary=self.vocabulary, top_k=2
        )

        result = train_model(
            self.token_ids,
            parameters,
            context_length=1,
            epochs=50,
            learning_rate=0.03,
            batch_size=4,
            seed=9,
            shuffle=False,
            vocabulary=self.vocabulary,
            probe_input_ids=[0],
            top_k=2,
        )

        self.assertEqual(len(result.loss_history), 50)
        self.assertEqual(result.training_examples, len(self.token_ids) - 1)
        self.assertLess(result.loss_history[-1], result.loss_history[0])
        self.assertGreater(sum(result.parameter_change_norms.values()), 0.0)
        self.assertTrue(any(
            not np.array_equal(initial_parameters[name], parameters[name])
            for name in parameters
        ))
        np.testing.assert_allclose(result.initial_prediction.probabilities, before_prediction.probabilities)
        self.assertFalse(np.allclose(
            result.initial_prediction.probabilities,
            result.final_prediction.probabilities,
        ))

    def test_same_seed_and_settings_reproduce_training(self):
        first_parameters = initialize_parameters(2, 4, hidden_dim=8, seed=31)
        second_parameters = initialize_parameters(2, 4, hidden_dim=8, seed=31)
        options = dict(
            context_length=1,
            epochs=5,
            learning_rate=0.02,
            batch_size=3,
            seed=14,
            shuffle=True,
            vocabulary=self.vocabulary,
            probe_input_ids=[1],
        )

        first = train_model(self.token_ids, first_parameters, **options)
        second = train_model(self.token_ids, second_parameters, **options)

        np.testing.assert_array_equal(first.loss_history, second.loss_history)
        for name in first_parameters:
            np.testing.assert_array_equal(first_parameters[name], second_parameters[name])
        np.testing.assert_array_equal(
            first.final_prediction.probabilities,
            second.final_prediction.probabilities,
        )

    def test_parameters_save_and_load_without_value_changes(self):
        parameters = initialize_parameters(2, 3, seed=7)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "small_gpt.npz"
            saved_path = save_parameters(parameters, path)
            restored = load_parameters(saved_path)

        self.assertEqual(set(restored), set(parameters))
        for name in parameters:
            np.testing.assert_array_equal(restored[name], parameters[name])

    def test_checkpoint_restores_parameters_and_vocabulary(self):
        parameters = initialize_parameters(2, 3, seed=17)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "checkpoint.npz"
            parameter_path, vocabulary_path = save_checkpoint(
                parameters, self.vocabulary, path
            )
            restored, restored_vocabulary = load_checkpoint(parameter_path)
            self.assertTrue(parameter_path.exists())
            self.assertTrue(vocabulary_path.exists())

        self.assertEqual(restored_vocabulary, self.vocabulary)
        for name in parameters:
            np.testing.assert_array_equal(restored[name], parameters[name])

    def test_epoch_callback_reports_progress_and_loss(self):
        parameters = initialize_parameters(2, 3, seed=4)
        updates = []
        result = train_model(
            self.token_ids[:8], parameters, context_length=1, epochs=3,
            batch_size=3, seed=2, shuffle=False,
            on_epoch_end=lambda epoch, total, loss: updates.append((epoch, total, loss)),
        )
        self.assertEqual([entry[0] for entry in updates], [1, 2, 3])
        self.assertTrue(all(entry[1] == 3 and np.isfinite(entry[2]) for entry in updates))
        np.testing.assert_allclose([entry[2] for entry in updates], result.loss_history)

    def test_training_rejects_insufficient_data(self):
        parameters = initialize_parameters(2, 3, seed=1)
        with self.assertRaises(ValueError):
            train_model([0, 1], parameters, context_length=2, epochs=1)


if __name__ == "__main__":
    unittest.main()
