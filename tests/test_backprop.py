"""Shape, value, and finite-difference checks for manual NumPy backpropagation."""
import unittest

import numpy as np

from modules.backprop import (
    attention_backward,
    attention_forward,
    backward_from_logits,
    forward_with_cache,
    gelu_backward,
    initialize_parameters,
    layer_norm_backward,
    layer_norm_forward,
    sgd_update,
    train_step,
)


def finite_difference(function, values, epsilon=1e-6):
    """Estimate the derivative of a scalar function at every array element."""
    values = np.asarray(values, dtype=float)
    numerical = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + epsilon
        positive = function()
        values[index] = original - epsilon
        negative = function()
        values[index] = original
        numerical[index] = (positive - negative) / (2.0 * epsilon)
    return numerical


class LayerNormGradientTests(unittest.TestCase):
    def test_input_scale_and_bias_gradients_match_finite_difference(self):
        inputs = np.array([[0.2, -0.4, 0.8], [1.1, 0.3, -0.2]])
        gamma = np.array([0.9, 1.2, -0.7])
        beta = np.array([0.1, -0.2, 0.3])
        upstream = np.array([[0.4, -0.8, 0.2], [0.3, 0.5, -0.6]])
        output, cache = layer_norm_forward(inputs, gamma, beta)
        input_grad, gamma_grad, beta_grad = layer_norm_backward(upstream, cache)

        def scalar_output():
            output_value, _ = layer_norm_forward(inputs, gamma, beta)
            return float(np.sum(output_value * upstream))

        numerical_input = finite_difference(scalar_output, inputs)
        numerical_gamma = finite_difference(scalar_output, gamma)
        numerical_beta = finite_difference(scalar_output, beta)
        np.testing.assert_allclose(input_grad, numerical_input, atol=2e-6)
        np.testing.assert_allclose(gamma_grad, numerical_gamma, atol=2e-6)
        np.testing.assert_allclose(beta_grad, numerical_beta, atol=2e-6)


class GeluGradientTests(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        values = np.array([-1.2, -0.1, 0.7, 1.4])
        upstream = np.array([0.3, -0.5, 0.8, 0.2])
        analytic = gelu_backward(upstream, values)

        def scalar_output():
            coefficient = np.sqrt(2.0 / np.pi)
            result = 0.5 * values * (
                1.0 + np.tanh(coefficient * (values + 0.044715 * values**3))
            )
            return float(np.sum(result * upstream))

        numerical = finite_difference(scalar_output, values)
        np.testing.assert_allclose(analytic, numerical, atol=2e-6)


class AttentionGradientTests(unittest.TestCase):
    def test_query_key_and_value_gradients_match_finite_difference(self):
        query = np.array([[0.2, -0.3], [0.7, 0.1]])
        key = np.array([[0.4, 0.5], [-0.2, 0.6]])
        value = np.array([[0.8, -0.4], [0.3, 0.9]])
        mask = np.tril(np.ones((2, 2), dtype=bool))
        upstream = np.array([[0.5, -0.7], [0.2, 0.6]])
        output, cache = attention_forward(query, key, value, mask=mask)
        query_grad, key_grad, value_grad = attention_backward(upstream, cache)

        def scalar_output():
            output_value, _ = attention_forward(query, key, value, mask=mask)
            return float(np.sum(output_value * upstream))

        np.testing.assert_allclose(query_grad, finite_difference(scalar_output, query), atol=2e-6)
        np.testing.assert_allclose(key_grad, finite_difference(scalar_output, key), atol=2e-6)
        np.testing.assert_allclose(value_grad, finite_difference(scalar_output, value), atol=2e-6)
        self.assertEqual(output.shape, upstream.shape)

    def test_causal_mask_blocks_future_key_and_value_gradients(self):
        query = np.array([[0.1, 0.2], [0.4, -0.3], [0.2, 0.8]])
        key = query.copy()
        value = np.arange(6, dtype=float).reshape(3, 2) / 5.0
        mask = np.tril(np.ones((3, 3), dtype=bool))
        upstream = np.zeros((3, 2))
        upstream[0] = [1.0, -0.5]  # Only the first query output contributes to the loss.
        _, cache = attention_forward(query, key, value, mask=mask)
        _, key_grad, value_grad = attention_backward(upstream, cache)
        np.testing.assert_array_equal(cache.weights[np.triu_indices(3, k=1)], 0.0)
        np.testing.assert_allclose(key_grad[1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(value_grad[1:], 0.0, atol=1e-12)


class FullModelBackpropTests(unittest.TestCase):
    def test_parameter_gradient_shapes_and_finiteness(self):
        parameters = initialize_parameters(vocabulary_size=5, model_dim=3, hidden_dim=4, seed=8)
        logits, cache = forward_with_cache(np.array([1, 2, 1]), parameters)
        upstream = np.arange(logits.size, dtype=float).reshape(logits.shape) / 10.0
        gradients = backward_from_logits(upstream, cache, parameters)

        self.assertEqual(set(gradients), set(parameters))
        for name, parameter in parameters.items():
            self.assertEqual(gradients[name].shape, parameter.shape, name)
            self.assertTrue(np.all(np.isfinite(gradients[name])), name)
        # The same token ID appears twice, so its embedding row receives both gradients.
        self.assertTrue(np.any(gradients["embedding"][1] != 0.0))

    def test_full_pipeline_selected_gradients_match_finite_difference(self):
        parameters = initialize_parameters(vocabulary_size=4, model_dim=3, hidden_dim=4, seed=15)
        token_ids = np.array([1, 2, 1])
        logits, cache = forward_with_cache(token_ids, parameters)
        upstream = np.array([
            [0.2, -0.1, 0.4, 0.3],
            [-0.3, 0.5, 0.1, -0.2],
            [0.6, 0.2, -0.4, 0.1],
        ])
        gradients = backward_from_logits(upstream, cache, parameters)

        # Non-unit LayerNorm parameters ensure the cached affine outputs are used correctly.
        parameters["ln1_gamma"][:] = [0.8, 1.1, 0.9]
        parameters["ln1_beta"][:] = [0.1, -0.2, 0.05]
        parameters["ln2_gamma"][:] = [1.2, 0.7, 0.95]
        parameters["ln2_beta"][:] = [-0.1, 0.03, 0.2]
        logits, cache = forward_with_cache(token_ids, parameters)
        gradients = backward_from_logits(upstream, cache, parameters)

        selections = {
            "embedding": (1, 0),
            "query_weights": (0, 1),
            "ln1_gamma": (1,),
            "ln1_beta": (0,),
            "ffn_weights_in": (1, 2),
            "ln2_beta": (2,),
            "output_weights": (0, 2),
        }
        epsilon = 1e-6
        for name, index in selections.items():
            parameter = parameters[name]
            original = parameter[index]
            parameter[index] = original + epsilon
            plus, _ = forward_with_cache(token_ids, parameters)
            positive = float(np.sum(plus * upstream))
            parameter[index] = original - epsilon
            minus, _ = forward_with_cache(token_ids, parameters)
            negative = float(np.sum(minus * upstream))
            parameter[index] = original
            numerical = (positive - negative) / (2.0 * epsilon)
            self.assertAlmostEqual(
                gradients[name][index], numerical, delta=3e-5,
                msg=f"gradient mismatch for {name}{index}",
            )

    def test_sgd_update_and_one_batch_step(self):
        parameters = initialize_parameters(vocabulary_size=4, model_dim=3, seed=3)
        token_ids = np.array([1, 2, 1])
        targets = np.array([2, 1, 3])
        before = {name: value.copy() for name, value in parameters.items()}
        loss, logits, gradients = train_step(token_ids, targets, parameters, learning_rate=0.01)

        self.assertTrue(np.isfinite(loss))
        self.assertEqual(logits.shape, (3, 4))
        for name in parameters:
            np.testing.assert_allclose(parameters[name], before[name] - 0.01 * gradients[name])

    def test_parameters_reproduce_forward_values_from_same_seed(self):
        first = initialize_parameters(4, 3, seed=21)
        second = initialize_parameters(4, 3, seed=21)
        logits_first, _ = forward_with_cache(np.array([1, 2]), first)
        logits_second, _ = forward_with_cache(np.array([1, 2]), second)
        np.testing.assert_array_equal(logits_first, logits_second)


if __name__ == "__main__":
    unittest.main()
