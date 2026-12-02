"""Tests for the educational NumPy self-attention implementation."""
import unittest

import numpy as np

from modules.self_attention import (
    scaled_dot_product_attention,
    self_attention,
    softmax,
)


class SoftmaxTests(unittest.TestCase):
    def test_each_row_is_a_probability_distribution(self):
        weights = softmax(np.array([[1.0, 2.0], [0.0, 0.0]]))
        np.testing.assert_allclose(weights.sum(axis=1), [1.0, 1.0])
        self.assertTrue(np.all(weights >= 0.0))

    def test_softmax_is_stable_for_large_scores(self):
        weights = softmax(np.array([[10000.0, 10001.0]]))
        self.assertTrue(np.all(np.isfinite(weights)))
        np.testing.assert_allclose(weights.sum(axis=1), [1.0])


class ScaledDotProductAttentionTests(unittest.TestCase):
    def test_zero_scores_give_uniform_weights_and_average_values(self):
        query = np.zeros((2, 2))
        key = np.zeros((3, 2))
        value = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

        output, weights = scaled_dot_product_attention(query, key, value)

        np.testing.assert_allclose(weights, np.full((2, 3), 1.0 / 3.0))
        np.testing.assert_allclose(output, np.tile(value.mean(axis=0), (2, 1)))

    def test_weights_and_outputs_have_expected_shapes(self):
        query = np.ones((4, 3))
        key = np.ones((4, 3))
        value = np.arange(8, dtype=float).reshape(4, 2)
        output, weights = scaled_dot_product_attention(query, key, value)
        self.assertEqual(weights.shape, (4, 4))
        self.assertEqual(output.shape, (4, 2))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(4))

    def test_incompatible_dimensions_raise_error(self):
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(np.ones((2, 3)), np.ones((2, 4)), np.ones((2, 4)))


class SelfAttentionTests(unittest.TestCase):
    def test_returns_query_key_value_weights_and_output(self):
        inputs = np.array([[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]])
        result = self_attention(inputs, seed=7)
        self.assertEqual(result.query.shape, (2, 3))
        self.assertEqual(result.key.shape, (2, 3))
        self.assertEqual(result.value.shape, (2, 3))
        self.assertEqual(result.weights.shape, (2, 2))
        self.assertEqual(result.output.shape, (2, 3))
        np.testing.assert_allclose(result.weights.sum(axis=1), [1.0, 1.0])

    def test_fixed_seed_is_reproducible(self):
        inputs = np.array([[1.0, 0.0], [0.0, 1.0]])
        first = self_attention(inputs, seed=19)
        second = self_attention(inputs, seed=19)
        np.testing.assert_array_equal(first.weights, second.weights)
        np.testing.assert_array_equal(first.output, second.output)

    def test_empty_or_non_matrix_input_raises_error(self):
        with self.assertRaises(ValueError):
            self_attention(np.array([]))
        with self.assertRaises(ValueError):
            self_attention(np.ones((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
