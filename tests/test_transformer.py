"""Tests for the educational decoder Transformer block."""
import unittest

import numpy as np

from modules.transformer import (
    decoder_transformer_block,
    layer_norm,
    sinusoidal_positional_encoding,
)


class PositionalEncodingTests(unittest.TestCase):
    def test_shape_and_positions(self):
        encoding = sinusoidal_positional_encoding(sequence_length=5, model_dim=7)
        self.assertEqual(encoding.shape, (5, 7))
        self.assertFalse(np.allclose(encoding[0], encoding[1]))
        self.assertTrue(np.all(np.isfinite(encoding)))

    def test_invalid_dimensions_raise_error(self):
        with self.assertRaises(ValueError):
            sinusoidal_positional_encoding(0, 4)


class LayerNormTests(unittest.TestCase):
    def test_normalizes_each_token_feature_vector(self):
        inputs = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
        normalized = layer_norm(inputs)
        np.testing.assert_allclose(normalized.mean(axis=1), [0.0, 0.0], atol=1e-6)
        self.assertTrue(np.all(np.isfinite(normalized)))


class DecoderTransformerTests(unittest.TestCase):
    def test_output_and_causal_attention_shapes(self):
        inputs = np.arange(20, dtype=float).reshape(5, 4) / 10.0
        result = decoder_transformer_block(inputs, seed=11)

        self.assertEqual(result.output.shape, inputs.shape)
        self.assertEqual(result.attention_weights.shape, (5, 5))
        self.assertEqual(result.causal_mask.shape, (5, 5))
        np.testing.assert_allclose(result.attention_weights.sum(axis=1), np.ones(5))
        self.assertTrue(np.all(result.attention_weights[np.triu_indices(5, k=1)] == 0.0))

    def test_changing_future_token_cannot_change_earlier_outputs(self):
        inputs = np.array([
            [0.2, 0.1, 0.4, 0.3],
            [0.5, 0.7, 0.2, 0.1],
            [0.3, 0.8, 0.6, 0.4],
            [0.9, 0.2, 0.1, 0.5],
        ])
        changed_future = inputs.copy()
        changed_future[3] = [100.0, -80.0, 40.0, 25.0]

        original_result = decoder_transformer_block(inputs, seed=23)
        changed_result = decoder_transformer_block(changed_future, seed=23)

        # Outputs at positions 0..2 must not depend on the modified position 3.
        np.testing.assert_allclose(
            original_result.output[:3], changed_result.output[:3], atol=1e-12
        )

    def test_residuals_keep_the_model_dimension(self):
        inputs = np.ones((3, 6))
        result = decoder_transformer_block(inputs, seed=5, hidden_dim=12)
        self.assertEqual(result.after_attention_residual.shape, (3, 6))
        self.assertEqual(result.ffn_hidden.shape, (3, 12))
        self.assertEqual(result.ffn_output.shape, (3, 6))
        self.assertEqual(result.output.shape, (3, 6))

    def test_fixed_seed_is_reproducible(self):
        inputs = np.array([[1.0, 0.0], [0.0, 1.0]])
        first = decoder_transformer_block(inputs, seed=101)
        second = decoder_transformer_block(inputs, seed=101)
        np.testing.assert_array_equal(first.attention_weights, second.attention_weights)
        np.testing.assert_array_equal(first.output, second.output)

    def test_empty_or_non_matrix_input_raises_error(self):
        with self.assertRaises(ValueError):
            decoder_transformer_block(np.empty((0, 4)))
        with self.assertRaises(ValueError):
            decoder_transformer_block(np.ones((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
