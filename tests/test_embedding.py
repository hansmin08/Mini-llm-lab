"""Embedding module tests using unittest and NumPy."""
import unittest

import numpy as np

from modules.embedding import (
    cosine_similarity_matrix,
    create_embedding_matrix,
    lookup_embeddings,
)


class EmbeddingTests(unittest.TestCase):
    def test_matrix_shape_matches_vocabulary_and_dimension(self):
        matrix = create_embedding_matrix(5, 8)
        self.assertEqual(matrix.shape, (5, 8))

    def test_same_seed_reproduces_same_matrix(self):
        first = create_embedding_matrix(4, 16, seed=123)
        second = create_embedding_matrix(4, 16, seed=123)
        np.testing.assert_array_equal(first, second)

    def test_different_seed_changes_matrix(self):
        first = create_embedding_matrix(4, 8, seed=1)
        second = create_embedding_matrix(4, 8, seed=2)
        self.assertFalse(np.array_equal(first, second))

    def test_repeated_token_id_returns_same_vector(self):
        matrix = create_embedding_matrix(3, 4, seed=42)
        vectors = lookup_embeddings([1, 1, 2], matrix)
        np.testing.assert_array_equal(vectors[0], vectors[1])
        np.testing.assert_array_equal(vectors[0], matrix[1])

    def test_cosine_similarity_for_known_vectors(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
        result = cosine_similarity_matrix(vectors)
        np.testing.assert_allclose(result, [[1.0, 0.0, 1.0],
                                            [0.0, 1.0, 0.0],
                                            [1.0, 0.0, 1.0]])

    def test_zero_vector_similarity_is_safe(self):
        result = cosine_similarity_matrix(np.array([[0.0, 0.0], [1.0, 0.0]]))
        np.testing.assert_array_equal(result, [[0.0, 0.0], [0.0, 1.0]])

    def test_invalid_dimensions_and_ids_raise(self):
        with self.assertRaises(ValueError):
            create_embedding_matrix(3, 0)
        with self.assertRaises(ValueError):
            lookup_embeddings([3], create_embedding_matrix(3, 4))


if __name__ == "__main__":
    unittest.main()
