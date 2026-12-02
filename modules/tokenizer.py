"""교육용 정규표현식 토크나이저 (실제 GPT BPE 구현이 아닙니다)."""
import re
from typing import Dict, List, Tuple

# 유니코드 단어 묶음 또는 문장부호 하나를 찾습니다. 흔한 축약형은 유지합니다.
TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    """문장을 단어와 문장부호로 나누고 공백은 결과에서 제외합니다."""
    if not isinstance(text, str):
        raise TypeError("text는 문자열이어야 합니다.")
    return TOKEN_PATTERN.findall(text)


def build_vocabulary(tokens: List[str]) -> Dict[str, int]:
    """처음 등장한 순서대로 고유 토큰에 0부터 ID를 부여합니다."""
    vocabulary: Dict[str, int] = {}
    for token in tokens:
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    return vocabulary


def encode(tokens: List[str], vocabulary: Dict[str, int] = None) -> Tuple[List[int], Dict[str, int]]:
    """토큰을 ID로 바꿉니다. 사전을 주지 않으면 입력에서 새로 만듭니다."""
    if vocabulary is None:
        vocabulary = build_vocabulary(tokens)
    missing = [token for token in tokens if token not in vocabulary]
    if missing:
        raise ValueError(f"사전에 없는 토큰: {missing[0]!r}")
    return [vocabulary[token] for token in tokens], vocabulary


def tokenize_with_ids(text: str) -> Tuple[List[str], List[int], Dict[str, int]]:
    """토큰, 토큰 ID 목록, 사전을 한 번에 반환합니다."""
    tokens = tokenize(text)
    ids, vocabulary = encode(tokens)
    return tokens, ids, vocabulary
