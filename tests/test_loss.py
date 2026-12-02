"""Tests for stable softmax and next-token cross-entropy gradients."""
import unittest

import numpy as np

from modules.loss import cross_entropy_with_gradients, softmax


class SoftmaxTests(unittest.TestCase):
    def test_probabilities_sum_to_one_per_row(self):
        probabilities = softmax(np.array([[1.0, 2.0, 3.0], [-2.0, 0.0, 2.0]]))
        np.testing.assert_allclose(probabilities.sum(axis=-1), [1.0, 1.0])
        self.assertTrue(np.all(probabilities >= 0.0))

    def test_large_logits_remain_finite(self):
        probabilities = softmax(np.array([[10000.0, 9999.0, -10000.0]]))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(), 1.0)


class CrossEntropyTests(unittest.TestCase):
    def test_known_mean_loss_and_gradient(self):
        logits = np.array([[2.0, 0.0], [0.0, 2.0]])
        targets = np.array([0, 1])
        loss, gradients = cross_entropy_with_gradients(logits, targets)

        expected_loss = np.log1p(np.exp(-2.0))
        np.testing.assert_allclose(loss, expected_loss)
        expected_gradients = (softmax(logits) - np.eye(2)) / 2.0
        np.testing.assert_allclose(gradients, expected_gradients)
        self.assertEqual(gradients.shape, logits.shape)

    def test_gradient_matches_finite_differences(self):
        logits = np.array([[0.2, -0.4, 1.1], [1.3, 0.1, -0.2]])
        targets = np.array([2, 0])
        _, gradients = cross_entropy_with_gradients(logits, targets)
        epsilon = 1e-6
        numerical = np.zeros_like(logits)

        for index in np.ndindex(logits.shape):
            plus = logits.copy()
            minus = logits.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            loss_plus = cross_entropy_with_gradients(plus, targets)[0]
            loss_minus = cross_entropy_with_gradients(minus, targets)[0]
            numerical[index] = (loss_plus - loss_minus) / (2.0 * epsilon)

        np.testing.assert_allclose(gradients, numerical, atol=1e-7)

    def test_ignore_index_excludes_loss_and_gradient(self):
        logits = np.array([[1.0, 0.0], [100.0, -100.0]])
        targets = np.array([0, -1])
        loss, gradients = cross_entropy_with_gradients(logits, targets, ignore_index=-1)
        expected_loss = np.log1p(np.exp(-1.0))
        np.testing.assert_allclose(loss, expected_loss)
        np.testing.assert_array_equal(gradients[1], [0.0, 0.0])

    def test_supports_a_single_vocabulary_logit_vector(self):
        loss, gradients = cross_entropy_with_gradients(np.array([0.0, 2.0]), np.array(1))
        np.testing.assert_allclose(loss, np.log1p(np.exp(-2.0)))
        self.assertEqual(gradients.shape, (2,))

    def test_invalid_targets_raise_error(self):
        with self.assertRaises(ValueError):
            cross_entropy_with_gradients(np.zeros((2, 3)), np.array([0]))
        with self.assertRaises(ValueError):
            cross_entropy_with_gradients(np.zeros((1, 3)), np.array([3]))
        with self.assertRaises(TypeError):
            cross_entropy_with_gradients(np.zeros((1, 3)), np.array([1.5]))


if __name__ == "__main__":
    unittest.main()
