# Mini LLM Laboratory

* Codex CLI를 통해 처음 제작하게 된 프로그램입니다.

LLM의 입력 처리 과정을 직접 구현하고 눈으로 살펴보는 교육용 프로젝트입니다.

## 진행 상황

- **1단계 Tokenization 완료**: 정규표현식으로 단어와 문장부호를 나누고, 처음 등장한 토큰부터 ID를 부여합니다. 실제 GPT BPE 토크나이저와는 다른 교육용 단순화 구현입니다.
- **2단계 Embedding 완료**: NumPy로 임베딩 행렬을 만들고 ID로 벡터를 조회합니다. 차원 선택, 벡터 시각화, 코사인 유사도 히트맵을 제공합니다.
- 임베딩은 고정된 난수 시드로 초기화되며 아직 학습되지 않았습니다. 무작위 벡터의 유사도에는 단어의 의미가 담겨 있지 않습니다.

## 프로젝트 구성

- `app.py`: Tokenization과 Embedding을 이어서 보여주는 Streamlit 앱
- `modules/tokenizer.py`: 정규표현식 토큰 분리 및 토큰 ID 부여
- `modules/embedding.py`: NumPy 임베딩 행렬, 벡터 조회, 코사인 유사도 계산
- `tests/test_tokenizer.py`: Tokenizer 테스트
- `tests/test_embedding.py`: Embedding 테스트
- `requirements.txt`: NumPy, Streamlit, Plotly 의존성 목록

## 설치와 실행

Python 3.9 이상이 필요합니다. 패키지 설치는 사용자 승인을 받은 뒤 프로젝트 폴더 안의 가상 환경에서 진행하세요.

```powershell
cd C:\Users\user\Documents\mini-llm-lab
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

앱에서 예제 문장을 불러오거나 직접 입력하면 토큰과 ID를 확인한 다음 임베딩 행렬을 볼 수 있습니다. 임베딩 차원은 4, 8, 16, 32 중에서 선택할 수 있습니다. 난수 시드는 42로 고정되어 같은 입력 어휘와 차원에서 같은 결과를 재현합니다.

## 테스트 실행

```powershell
python -m unittest discover -s tests -v
```

Tokenizer 테스트는 표준 라이브러리만 사용하며, Embedding 테스트에는 NumPy가 필요합니다.
