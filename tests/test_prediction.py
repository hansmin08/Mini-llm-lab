"""Tests for linear vocabulary projection and next-token prediction."""
import unittest

import numpy as np

from modules.prediction import (
    create_output_layer,
    predict_next_token,
)


class OutputLayerTests(unittest.TestCase):
    def test_output_layer_shape_and_seed_reproducibility(self):
        first_weights, first_bias = create_output_layer(4, 6, seed=17)
        second_weights, second_bias = create_output_layer(4, 6, seed=17)
        self.assertEqual(first_weights.shape, (4, 6))
        self.assertEqual(first_bias.shape, (6,))
        np.testing.assert_array_equal(first_weights, second_weights)
        np.testing.assert_array_equal(first_bias, second_bias)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = {"red": 0, "green": 1, "blue": 2}

    def test_logits_match_linear_projection(self):
        hidden_state = np.array([2.0, -1.0])
        weights = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
        bias = np.array([0.5, -0.5, 1.0])

        result = predict_next_token(
            hidden_state, weights, self.vocabulary, top_k=3, output_bias=bias
        )

        np.testing.assert_allclose(result.logits, [2.5, -2.5, -2.0])

    def test_probabilities_are_stable_and_sum_to_one(self):
        hidden_state = np.array([1000.0, 0.0])
        weights = np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
        result = predict_next_token(hidden_state, weights, self.vocabulary, top_k=3)

        self.assertTrue(np.all(np.isfinite(result.probabilities)))
        self.assertTrue(np.all(result.probabilities >= 0.0))
        np.testing.assert_allclose(result.probabilities.sum(), 1.0)
        self.assertAlmostEqual(result.probabilities[0], 1.0)

    def test_top_k_is_ordered_by_probability(self):
        hidden_state = np.array([1.0, 0.0])
        weights = np.array([[0.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
        result = predict_next_token(hidden_state, weights, self.vocabulary, top_k=2)

        self.assertEqual(result.top_tokens, ("green", "blue"))
        self.assertEqual(result.top_indices.tolist(), [1, 2])

    def test_same_input_and_weights_give_same_prediction(self):
        hidden_state = np.array([0.3, -0.8, 1.2])
        weights, bias = create_output_layer(3, 3, seed=29)
        first = predict_next_token(hidden_state, weights, self.vocabulary, 2, bias)
        second = predict_next_token(hidden_state, weights, self.vocabulary, 2, bias)

        np.testing.assert_array_equal(first.logits, second.logits)
        np.testing.assert_array_equal(first.probabilities, second.probabilities)
        self.assertEqual(first.top_tokens, second.top_tokens)

    def test_top_k_larger_than_vocabulary_returns_all_tokens(self):
        result = predict_next_token(
            np.array([1.0, 2.0]), np.ones((2, 3)), self.vocabulary, top_k=10
        )
        self.assertEqual(len(result.top_tokens), 3)

    def test_invalid_inputs_raise_errors(self):
        with self.assertRaises(ValueError):
            create_output_layer(0, 3)
        with self.assertRaises(ValueError):
            predict_next_token(np.array([1.0]), np.ones((2, 3)), self.vocabulary)
        with self.assertRaises(ValueError):
            predict_next_token(np.array([1.0, 2.0]), np.ones((2, 3)), self.vocabulary, top_k=0)


if __name__ == "__main__":
    unittest.main()
