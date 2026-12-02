"""표준 라이브러리 unittest를 사용한 토크나이저 테스트."""
import unittest

from modules.tokenizer import build_vocabulary, encode, tokenize, tokenize_with_ids


class TokenizerTests(unittest.TestCase):
    def test_words_and_punctuation(self):
        self.assertEqual(tokenize("Hello, world!"), ["Hello", ",", "world", "!"])

    def test_korean(self):
        self.assertEqual(tokenize("안녕, 세상!"), ["안녕", ",", "세상", "!"])

    def test_repeated_tokens_share_id(self):
        tokens, ids, vocabulary = tokenize_with_ids("go go!")
        self.assertEqual(tokens, ["go", "go", "!"])
        self.assertEqual(ids, [0, 0, 1])
        self.assertEqual(vocabulary, {"go": 0, "!": 1})

    def test_whitespace_only(self):
        self.assertEqual(tokenize("  \n\t"), [])

    def test_contraction(self):
        self.assertEqual(tokenize("can't"), ["can't"])

    def test_existing_vocabulary(self):
        vocabulary = build_vocabulary(["a", "b"])
        self.assertEqual(encode(["b", "a"], vocabulary)[0], [1, 0])
        with self.assertRaises(ValueError):
            encode(["unknown"], vocabulary)

    def test_non_string_input(self):
        with self.assertRaises(TypeError):
            tokenize(123)


if __name__ == "__main__":
    unittest.main()
