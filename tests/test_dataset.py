"""Tests for fixed vocabularies and next-token example generation."""
import unittest

import numpy as np

from modules.dataset import (
    UNK_TOKEN,
    Vocabulary,
    build_vocabulary,
    create_next_token_sequences,
)


class VocabularyTests(unittest.TestCase):
    def test_builds_fixed_vocabulary_from_corpus(self):
        vocabulary = build_vocabulary(["Hi, world!", "Hi again."])
        self.assertEqual(vocabulary.token_to_id[UNK_TOKEN], 0)
        self.assertEqual(vocabulary.token_to_id["Hi"], vocabulary.encode_text("Hi")[0])
        self.assertEqual(sorted(vocabulary.token_to_id.values()), list(range(len(vocabulary))))
        # Encoding later text does not add entries or change the existing IDs.
        before = vocabulary.token_to_id.copy()
        vocabulary.encode_text("new words")
        self.assertEqual(vocabulary.token_to_id, before)

    def test_encodes_and_decodes_a_sentence(self):
        vocabulary = Vocabulary.from_texts(["Hello, world!"])
        encoded = vocabulary.encode_text("Hello, world!")
        self.assertEqual(vocabulary.decode_ids(encoded), ["Hello", ",", "world", "!"])
        self.assertEqual(vocabulary.decode_text(encoded), "Hello, world!")

    def test_unknown_tokens_map_to_unk_by_default(self):
        vocabulary = Vocabulary.from_texts(["known"])
        self.assertEqual(vocabulary.encode_text("unknown"), [vocabulary.unk_id])
        self.assertEqual(vocabulary.decode_text([vocabulary.unk_id]), UNK_TOKEN)

    def test_unknown_tokens_can_raise_error(self):
        vocabulary = Vocabulary.from_texts(["known"])
        with self.assertRaises(ValueError):
            vocabulary.encode_text("unknown", unknown="error")
        with self.assertRaises(ValueError):
            vocabulary.encode_tokens(["known"], unknown="ignore")

    def test_invalid_decode_ids_raise_error(self):
        vocabulary = Vocabulary.from_texts(["known"])
        with self.assertRaises(ValueError):
            vocabulary.decode_ids([len(vocabulary)])


class NextTokenSequenceTests(unittest.TestCase):
    def test_creates_one_token_shifted_windows(self):
        inputs, targets = create_next_token_sequences(np.array([4, 5, 6, 7]), context_length=2)
        np.testing.assert_array_equal(inputs, [[4, 5], [5, 6]])
        np.testing.assert_array_equal(targets, [[5, 6], [6, 7]])

    def test_short_sequence_returns_empty_windows_with_expected_shape(self):
        inputs, targets = create_next_token_sequences([1, 2], context_length=2)
        self.assertEqual(inputs.shape, (0, 2))
        self.assertEqual(targets.shape, (0, 2))

        empty_inputs, empty_targets = create_next_token_sequences([], context_length=2)
        self.assertEqual(empty_inputs.shape, (0, 2))
        self.assertEqual(empty_targets.shape, (0, 2))

    def test_invalid_context_or_ids_raise_error(self):
        with self.assertRaises(ValueError):
            create_next_token_sequences([1, 2], context_length=0)
        with self.assertRaises(TypeError):
            create_next_token_sequences([1.0, 2.0], context_length=1)


if __name__ == "__main__":
    unittest.main()
