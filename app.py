"""Mini LLM Laboratory: stages 1-6, including a small training workspace."""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from modules.backprop import initialize_parameters
from modules.dataset import build_vocabulary
from modules.embedding import cosine_similarity_matrix, create_embedding_matrix
from modules.prediction import create_output_layer, predict_next_token
from modules.self_attention import self_attention
from modules.tokenizer import tokenize, tokenize_with_ids
from modules.transformer import decoder_transformer_block
from modules.training import (
    load_checkpoint,
    predict_with_parameters,
    save_checkpoint,
    train_model,
)

st.set_page_config(page_title="Mini LLM Lab | Small GPT Training", page_icon="🧪", layout="wide")
st.title("🧪 Mini LLM Laboratory")
st.markdown(
    "단계별로 토큰화부터 작은 모델의 학습까지 살펴봅니다: "
    "**Tokenization → Embedding → Self-Attention → Transformer → Next Token Prediction → Training**."
)

example = "Hello, world! LLMs learn from text."
if "tokenizer_input" not in st.session_state:
    st.session_state.tokenizer_input = example
st.caption("예제를 불러오거나 직접 문장을 입력해 보세요.")
if st.button("예제 문장 불러오기"):
    st.session_state.tokenizer_input = example
text = st.text_area(
    "토큰화할 문장", key="tokenizer_input", height=120,
    placeholder="예: 안녕하세요, Mini LLM Laboratory!",
)

if text:
    tokens, token_ids, vocabulary = tokenize_with_ids(text)
    unique_count = len(vocabulary)

    st.header("1단계 · Tokenization")
    st.markdown(
        "**교육용 정규표현식 토크나이저**입니다. 단어와 문장부호를 분리합니다. "
        "실제 GPT에서 사용하는 BPE 토크나이저와는 다릅니다."
    )
    metric1, metric2 = st.columns(2)
    metric1.metric("토큰 개수", len(tokens))
    metric2.metric("고유 토큰 개수", unique_count)
    st.markdown("#### 분리된 토큰")
    if tokens:
        st.write("　".join(f"`{token}`" for token in tokens))
    else:
        st.info("공백만 입력되어 토큰이 없습니다.")
    st.dataframe(
        [{"위치": index + 1, "토큰": token, "ID": token_id}
         for index, (token, token_id) in enumerate(zip(tokens, token_ids))],
        use_container_width=True, hide_index=True,
    )
    with st.expander("토큰화 원리", expanded=False):
        st.markdown(
            "정규표현식이 유니코드 단어와 문장부호를 찾아 순서대로 나눕니다. "
            "처음 등장한 고유 토큰에는 0부터 ID를 붙이고, 반복 토큰은 같은 ID를 사용합니다. "
            "공백은 토큰에서 제외됩니다."
        )

    st.header("2단계 · Embedding")
    st.markdown(
        "토큰 ID를 임베딩 행렬의 행 번호로 사용해 벡터를 가져옵니다. "
        "이 실험의 벡터는 **고정된 난수 시드로 무작위 초기화**되며 학습되지 않았습니다. "
        "따라서 코사인 유사도가 높거나 낮아도 단어의 의미가 비슷하다는 뜻이 아닙니다."
    )
    embedding_dim = st.selectbox("임베딩 차원 (Dimension)", [4, 8, 16, 32], index=1)
    seed = 42
    embedding_matrix = create_embedding_matrix(unique_count, embedding_dim, seed=seed)
    id_to_token = {token_id: token for token, token_id in vocabulary.items()}
    st.caption(
        f"난수 시드: {seed} · 임베딩 행렬 형태: "
        f"(고유 토큰 수 {unique_count}, 차원 {embedding_dim}) = {embedding_matrix.shape}"
    )

    if unique_count:
        st.markdown("#### 임베딩 행렬")
        st.caption("행은 토큰 ID, 열은 임베딩 차원입니다. 각 행 전체가 해당 토큰의 벡터입니다.")
        matrix_rows = []
        for token_id, token in id_to_token.items():
            row = {"토큰 ID": token_id, "토큰": token}
            row.update({f"차원 {dimension + 1}": float(value)
                        for dimension, value in enumerate(embedding_matrix[token_id])})
            matrix_rows.append(row)
        st.dataframe(matrix_rows, use_container_width=True, hide_index=True)

        selected_token = st.selectbox("벡터를 자세히 볼 토큰", list(vocabulary.keys()))
        selected_id = vocabulary[selected_token]
        selected_vector = embedding_matrix[selected_id]
        st.markdown(f"#### `{selected_token}`의 임베딩 벡터 (ID {selected_id})")
        st.code("[" + ", ".join(f"{value:.4f}" for value in selected_vector) + "]", language="text")
        vector_fig = go.Figure(go.Bar(
            x=[f"차원 {index + 1}" for index in range(embedding_dim)],
            y=selected_vector,
            marker_color="#0ea5a4",
            hovertemplate="%{x}<br>값: %{y:.4f}<extra></extra>",
        ))
        vector_fig.update_layout(xaxis_title="벡터의 차원", yaxis_title="무작위 값", showlegend=False)
        st.plotly_chart(vector_fig, use_container_width=True)

        st.markdown("#### 토큰 간 코사인 유사도")
        st.markdown(
            "코사인 유사도는 두 벡터가 이루는 각도의 코사인입니다. 값은 보통 -1에서 1 사이이며, "
            "벡터의 길이보다 방향을 비교합니다. 아래 값은 무작위 초기 벡터에서 계산되어 "
            "**언어적·의미적 관계를 나타내지 않습니다.**"
        )
        similarity = cosine_similarity_matrix(embedding_matrix)
        token_labels = [id_to_token[token_id] for token_id in range(unique_count)]
        heatmap = go.Figure(go.Heatmap(
            z=similarity,
            x=token_labels,
            y=token_labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            colorbar_title="유사도",
            hovertemplate="행 토큰: %{y}<br>열 토큰: %{x}<br>코사인 유사도: %{z:.3f}<extra></extra>",
        ))
        heatmap.update_layout(xaxis_title="토큰", yaxis_title="토큰", yaxis_autorange="reversed")
        st.plotly_chart(heatmap, use_container_width=True)
        with st.expander("임베딩 학습 원리", expanded=False):
            st.markdown(
                "**토큰 ID**는 사전에서 토큰을 찾기 위한 정수 표식입니다. ID 자체의 크기나 차이는 "
                "단어의 의미나 유사도를 말해주지 않습니다. **임베딩 벡터**는 학습 가능한 실수들의 목록이며, "
                "임베딩 행렬에서 ID에 해당하는 행을 꺼냅니다. 행렬의 형태는 `(어휘 크기, 임베딩 차원)`입니다.\n\n"
                "차원은 토큰마다 저장할 숫자의 개수입니다. 차원이 커지면 표현 공간이 넓어지고 행렬도 커집니다.\n\n"
                "실제 LLM은 임베딩 행렬을 보통 작은 값으로 초기화한 뒤, 다음 토큰 예측 등의 학습 목표에 대한 "
                "오차를 줄이도록 역전파와 최적화로 값을 바꿉니다. 여러 문맥에서 유용한 예측을 하도록 학습되면서 "
                "벡터에 통계적 관계가 담길 수 있습니다. 여기서는 그 학습을 아직 수행하지 않습니다."
            )

        st.header("3단계 · Self-Attention")
        st.markdown(
            "각 입력 벡터에서 **Query(Q), Key(K), Value(V)**를 만듭니다. Q와 모든 K의 내적을 "
            "차원 크기의 제곱근으로 나누고, Softmax로 Attention Weight를 구합니다. "
            "마지막으로 이 가중치로 V들을 더해 각 위치의 새 벡터를 계산합니다."
        )
        attention = self_attention(embedding_matrix[token_ids], seed=123)
        position_labels = [f"{index + 1}: {token}" for index, token in enumerate(tokens)]
        st.caption(
            f"입력 벡터 형태: {embedding_matrix[token_ids].shape} · "
            f"Q/K/V 형태: {attention.query.shape} · 결과 형태: {attention.output.shape}"
        )

        with st.expander("계산 과정: Q, K, V → 점수 → Softmax → 가중합", expanded=False):
            st.markdown(
                "- **Q = XWQ, K = XWK, V = XWV**: 입력 X를 서로 다른 가중치 행렬로 투영합니다.\n"
                "- **점수 = QKᵀ / √dₖ**: 각 Query와 각 Key의 관련 점수를 계산하고, 차원이 커질 때 점수가 지나치게 커지지 않도록 나눕니다.\n"
                "- **Weight = Softmax(점수)**: 각 Query 행의 점수를 0~1 확률로 바꾸며, 한 행의 합은 1입니다.\n"
                "- **출력 = Weight × V**: 참고 비율만큼 Value 벡터를 섞어 각 토큰 위치의 결과 벡터를 만듭니다."
            )
            st.caption(
                "이 실습에서는 Q/K/V 투영 행렬도 시드 123으로 무작위 초기화하며 학습하지 않습니다. "
                "인과 마스크를 적용하지 않은 단일 헤드 교육용 계산입니다."
            )

        st.markdown("#### Attention Weight 히트맵")
        st.caption("행은 정보를 모으는 Query 위치, 열은 참고할 Key 위치입니다. 각 행의 Weight 합은 1입니다.")
        attention_heatmap = go.Figure(go.Heatmap(
            z=attention.weights,
            x=position_labels,
            y=position_labels,
            zmin=0,
            zmax=1,
            colorscale="Viridis",
            colorbar_title="Weight",
            hovertemplate="Query: %{y}<br>Key: %{x}<br>Weight: %{z:.3f}<extra></extra>",
        ))
        attention_heatmap.update_layout(
            xaxis_title="참고하는 Key 위치",
            yaxis_title="계산 중인 Query 위치",
            yaxis_autorange="reversed",
        )
        st.plotly_chart(attention_heatmap, use_container_width=True)

        st.markdown("#### Attention 결과 벡터")
        output_rows = []
        for position, (token, output_vector) in enumerate(zip(tokens, attention.output)):
            row = {"위치": position + 1, "토큰": token}
            row.update({f"차원 {dimension + 1}": float(value)
                        for dimension, value in enumerate(output_vector)})
            output_rows.append(row)
        st.dataframe(output_rows, use_container_width=True, hide_index=True)
        st.caption(
            "주의: 임베딩과 Q/K/V 가중치가 모두 무작위이며 학습되지 않았습니다. "
            "따라서 이 Weight는 의미를 이해하거나 단어 중요도를 학습한 결과가 아닙니다."
        )

        st.header("4단계 · Decoder Transformer Block")
        st.markdown(
            "Transformer Block은 위치 정보를 더하고, **미래 토큰을 가리는 Attention**, "
            "Residual Connection, Layer Normalization, Feed Forward Network를 차례로 적용합니다. "
            "아래 구현은 이해를 위한 단일 헤드 Pre-LayerNorm 디코더 블록입니다."
        )
        transformer = decoder_transformer_block(embedding_matrix[token_ids], seed=2024)
        st.caption(
            f"입력 형태: {embedding_matrix[token_ids].shape} · "
            f"위치 인코딩: {transformer.positional_encoding.shape} · "
            f"FFN 은닉 형태: {transformer.ffn_hidden.shape} · "
            f"블록 출력: {transformer.output.shape}"
        )

        with st.expander("블록의 계산 순서와 수학적 의미", expanded=True):
            st.markdown(
                "1. **Positional Encoding**: 토큰 임베딩에 위치별 사인/코사인 값을 더합니다. "
                "같은 토큰도 문장 안의 위치를 구분할 수 있습니다.\n"
                "2. **Causal Self-Attention**: 점수 `QKᵀ / √dₖ`에서 미래 위치를 `-∞`로 가린 뒤 "
                "Softmax를 적용합니다. 가려진 위치의 Weight는 정확히 0이 됩니다.\n"
                "3. **Residual + LayerNorm**: `X + Attention(LayerNorm(X))`처럼 입력을 더해 정보를 전달하고, "
                "각 토큰 벡터의 평균·분산을 정돈해 계산을 안정화합니다.\n"
                "4. **Feed Forward Network**: 각 위치에 독립적으로 `GELU(XW₁ + b₁)W₂ + b₂`를 적용해 "
                "특징을 확장했다가 원래 차원으로 되돌립니다.\n"
                "5. **두 번째 Residual**: FFN 결과를 입력에 더해 블록의 최종 표현을 만듭니다."
            )
            st.caption(
                "이번 학습용 블록의 가중치는 고정 시드로 무작위 생성되어 학습되지 않았습니다. "
                "실제 GPT는 이 가중치를 다음 토큰 예측 학습으로 조정하며, 보통 여러 Attention Head와 블록을 쌓습니다."
            )

        st.markdown("#### Causal Attention Weight 히트맵")
        st.caption(
            "행은 현재 Query, 열은 참고 대상 Key입니다. 오른쪽 위 삼각형(미래 위치)은 마스크되어 Weight가 0입니다."
        )
        causal_heatmap = go.Figure(go.Heatmap(
            z=transformer.attention_weights,
            x=position_labels,
            y=position_labels,
            zmin=0,
            zmax=1,
            colorscale="Viridis",
            colorbar_title="Weight",
            hovertemplate="Query: %{y}<br>Key: %{x}<br>Weight: %{z:.3f}<extra></extra>",
        ))
        causal_heatmap.update_layout(
            xaxis_title="참고하는 Key 위치",
            yaxis_title="현재 Query 위치",
            yaxis_autorange="reversed",
        )
        st.plotly_chart(causal_heatmap, use_container_width=True)

        st.markdown("#### Transformer Block 출력 벡터")
        transformer_rows = []
        for position, (token, output_vector) in enumerate(zip(tokens, transformer.output)):
            row = {"위치": position + 1, "토큰": token}
            row.update({f"차원 {dimension + 1}": float(value)
                        for dimension, value in enumerate(output_vector)})
            transformer_rows.append(row)
        st.dataframe(transformer_rows, use_container_width=True, hide_index=True)

        st.header("5단계 · Next Token Prediction")
        st.markdown(
            "Transformer의 **마지막 위치 출력 벡터**를 선형 출력층에 넣어 어휘의 각 토큰에 대한 "
            "점수(Logit)를 계산하고, Softmax로 확률로 바꿉니다."
        )
        st.warning(
            "이 앱의 Transformer와 출력층 가중치는 모두 고정 시드로 무작위 생성되어 학습되지 않았습니다. "
            "따라서 표시되는 후보와 확률은 실제 언어 예측 결과가 아닙니다. "
            "교육용 토크나이저가 입력 문장으로 만든 작은 어휘만 사용합니다."
        )

        prediction_seed = 314
        output_weights, output_bias = create_output_layer(
            model_dim=transformer.output.shape[1],
            vocabulary_size=unique_count,
            seed=prediction_seed,
        )
        max_top_k = min(10, unique_count)
        top_k = st.slider(
            "표시할 Top-K 후보 수", min_value=1, max_value=max_top_k,
            value=min(5, max_top_k),
        )
        prediction = predict_next_token(
            hidden_state=transformer.output[-1],
            output_weights=output_weights,
            output_bias=output_bias,
            vocabulary=vocabulary,
            top_k=top_k,
        )
        prediction_metric, sum_metric = st.columns(2)
        prediction_metric.metric(
            "가장 높은 후보",
            prediction.top_tokens[0],
            f"확률 {prediction.probabilities[prediction.top_indices[0]]:.2%}",
        )
        sum_metric.metric("전체 어휘 확률 합계", f"{prediction.probabilities.sum():.6f}")

        st.markdown("#### Vocabulary Logits와 Softmax 확률")
        st.caption(
            f"출력층 형태: {output_weights.shape} · 난수 시드: {prediction_seed} · "
            "Logit은 정규화 전 점수이며, Softmax 확률은 모든 어휘에서 합계 1이 됩니다."
        )
        token_by_id = {token_id: token for token, token_id in vocabulary.items()}
        prediction_labels = [token_by_id[token_id] for token_id in range(unique_count)]
        top_id_set = set(int(token_id) for token_id in prediction.top_indices)
        probability_fig = go.Figure(go.Bar(
            x=prediction_labels,
            y=prediction.probabilities,
            marker_color=["#7c3aed" if token_id in top_id_set else "#94a3b8"
                          for token_id in range(unique_count)],
            text=[f"{probability:.1%}" if token_id in top_id_set else ""
                  for token_id, probability in enumerate(prediction.probabilities)],
            textposition="outside",
            hovertemplate="토큰: %{x}<br>확률: %{y:.4%}<extra></extra>",
        ))
        probability_fig.update_layout(
            xaxis_title="다음 토큰 후보",
            yaxis_title="Softmax 확률",
            yaxis_tickformat=".0%",
            showlegend=False,
        )
        st.plotly_chart(probability_fig, use_container_width=True)

        prediction_rows = []
        for token_id, token in token_by_id.items():
            prediction_rows.append({
                "토큰 ID": token_id,
                "토큰": token,
                "Logit": float(prediction.logits[token_id]),
                "확률": float(prediction.probabilities[token_id]),
                "Top-K": "포함" if token_id in top_id_set else "",
            })
        prediction_rows.sort(key=lambda row: row["확률"], reverse=True)
        st.dataframe(prediction_rows, use_container_width=True, hide_index=True)
        with st.expander("Linear Output Layer와 Softmax 계산", expanded=False):
            st.markdown(
                "- 마지막 토큰의 은닉 벡터를 `h`라고 하면, 출력층은 `logits = hW + b`를 계산합니다. "
                "`W`의 각 열은 어휘의 한 토큰 점수에 대응합니다.\n"
                "- Softmax는 `exp(logit - max(logits))`를 계산한 뒤 전체 합으로 나눕니다. "
                "최댓값을 먼저 빼면 큰 Logit에서도 수치 오버플로를 줄일 수 있습니다.\n"
                "- 확률이 높은 순서로 Top-K를 고릅니다. 여기서는 가중치를 고정 시드로 무작위 초기화했기 때문에 "
                "높은 점수가 문법이나 의미를 학습했다는 뜻은 아닙니다."
            )
    else:
        st.info("임베딩을 보려면 단어 또는 문장부호가 포함된 문장을 입력하세요.")
else:
    st.info("문장을 입력하면 Tokenization부터 Transformer Block까지 결과를 연속해서 확인할 수 있습니다.")

st.divider()
st.header("6단계 · Small GPT Training")
st.info(
    "위 1~5단계 화면은 원리 관찰용 고정 시드 무작위 모델입니다. "
    "아래 학습 공간은 별도의 매개변수로 실제 업데이트를 수행하며, 학습 전/후 결과를 나란히 보여줍니다."
)

default_training_text = (
    "the cat sat . the cat slept . the dog sat . the dog slept . "
    "the cat sat . the dog slept ."
)
if "small_gpt_training_text" not in st.session_state:
    st.session_state.small_gpt_training_text = default_training_text
training_text = st.text_area(
    "학습 텍스트",
    key="small_gpt_training_text",
    height=150,
    help="고정 어휘를 만들고 한 칸씩 이동하는 다음 토큰 학습 예제로 나눕니다.",
)

setting1, setting2, setting3, setting4 = st.columns(4)
with setting1:
    training_epochs = st.number_input("Epoch", min_value=1, max_value=500, value=30, step=1)
with setting2:
    training_learning_rate = st.number_input(
        "Learning Rate", min_value=0.0001, max_value=1.0, value=0.03,
        step=0.005, format="%.4f",
    )
with setting3:
    training_batch_size = st.number_input(
        "Batch Size", min_value=1, max_value=512, value=8, step=1
    )
with setting4:
    training_model_dim = st.selectbox(
        "모델 차원", [4, 8, 16, 32], index=1, key="small_gpt_model_dim"
    )
context_length = st.slider("문맥 길이", min_value=1, max_value=16, value=4)
st.caption("시드는 2026으로 고정됩니다. 모델은 입력 문장으로 만든 작은 어휘를 사용합니다.")

if st.button("학습 시작", type="primary", key="start_small_gpt_training"):
    if not training_text.strip():
        st.error("학습 텍스트를 입력해 주세요.")
    else:
        try:
            training_vocabulary = build_vocabulary([training_text])
            training_ids = np.asarray(training_vocabulary.encode_text(training_text), dtype=int)
            if len(training_ids) <= context_length:
                raise ValueError(
                    f"학습 예제를 만들려면 토큰이 최소 {context_length + 1}개 필요합니다. "
                    f"현재 토큰 수는 {len(training_ids)}개입니다."
                )

            model_parameters = initialize_parameters(
                vocabulary_size=len(training_vocabulary),
                model_dim=int(training_model_dim),
                seed=2026,
            )
            progress_bar = st.progress(0.0)
            progress_message = st.empty()

            def show_epoch_progress(epoch, total_epochs, epoch_loss):
                progress_bar.progress(epoch / total_epochs)
                progress_message.caption(
                    f"Epoch {epoch}/{total_epochs} · 평균 Training Loss: {epoch_loss:.6f}"
                )

            training_result = train_model(
                token_ids=training_ids,
                parameters=model_parameters,
                context_length=context_length,
                epochs=int(training_epochs),
                learning_rate=float(training_learning_rate),
                batch_size=int(training_batch_size),
                seed=2026,
                shuffle=True,
                vocabulary=training_vocabulary.token_to_id,
                probe_input_ids=training_ids[-context_length:],
                top_k=min(5, len(training_vocabulary)),
                on_epoch_end=show_epoch_progress,
            )
            st.session_state.small_gpt_training_result = {
                "result": training_result,
                "vocabulary": training_vocabulary.token_to_id.copy(),
                "training_text": training_text,
                "probe_input_ids": training_ids[-context_length:].copy(),
            }
            st.session_state.pop("small_gpt_loaded_model", None)
            progress_bar.progress(1.0)
            progress_message.success("학습이 완료되었습니다. 아래에서 Loss와 예측 변화를 확인하세요.")
        except (ValueError, TypeError) as error:
            st.error(f"학습 데이터를 확인해 주세요: {error}")
        except Exception as error:
            st.error(f"학습 중 문제가 발생했습니다: {error}")

training_record = st.session_state.get("small_gpt_training_result")
if training_record is not None:
    training_result = training_record["result"]
    vocabulary = training_record["vocabulary"]
    token_by_id = {token_id: token for token, token_id in vocabulary.items()}
    ordered_tokens = [token_by_id[token_id] for token_id in range(len(token_by_id))]

    st.success("학습 완료 · 아래 매개변수는 SGD 업데이트를 거친 학습 모델입니다.")
    loss_col, change_col = st.columns(2)
    loss_col.metric(
        "Epoch 평균 Training Loss",
        f"{training_result.loss_history[-1]:.5f}",
        f"시작 {training_result.loss_history[0]:.5f} 기준",
    )
    change_col.metric(
        "전체 매개변수 변화량 (L2 합)",
        f"{sum(training_result.parameter_change_norms.values()):.5f}",
    )

    loss_figure = go.Figure(go.Scatter(
        x=list(range(1, len(training_result.loss_history) + 1)),
        y=training_result.loss_history,
        mode="lines+markers",
        name="Training Loss",
        line=dict(color="#7c3aed", width=3),
    ))
    loss_figure.update_layout(
        title="Epoch별 평균 Training Loss",
        xaxis_title="Epoch",
        yaxis_title="Cross-Entropy Loss",
        showlegend=False,
    )
    st.plotly_chart(loss_figure, use_container_width=True)

    st.markdown("#### 학습 전후 다음 토큰 확률 비교")
    comparison = go.Figure()
    comparison.add_trace(go.Bar(
        x=ordered_tokens,
        y=training_result.initial_prediction.probabilities,
        name="학습 전 (무작위 초기 가중치)",
        marker_color="#94a3b8",
    ))
    comparison.add_trace(go.Bar(
        x=ordered_tokens,
        y=training_result.final_prediction.probabilities,
        name="학습 후 (업데이트된 가중치)",
        marker_color="#7c3aed",
    ))
    comparison.update_layout(
        barmode="group",
        xaxis_title="다음 토큰 후보",
        yaxis_title="확률",
        yaxis_tickformat=".0%",
        legend_title="모델 상태",
    )
    st.plotly_chart(comparison, use_container_width=True)

    with st.expander("학습 모델 저장", expanded=False):
        st.caption("매개변수는 NPZ, 토큰-ID 대응표는 JSON으로 프로젝트의 models 폴더에 저장합니다.")
        save_name = st.text_input(
            "파일 이름", value="small_gpt_checkpoint.npz", key="small_gpt_save_name"
        )
        if st.button("현재 학습 모델 저장", key="save_small_gpt_model"):
            safe_name = Path(save_name.strip()).name
            if not safe_name:
                st.error("저장할 파일 이름을 입력해 주세요.")
            else:
                if not safe_name.lower().endswith(".npz"):
                    safe_name += ".npz"
                model_directory = Path(__file__).resolve().parent / "models"
                try:
                    model_directory.mkdir(parents=True, exist_ok=True)
                    parameter_path, vocabulary_path = save_checkpoint(
                        training_result.parameters,
                        vocabulary,
                        model_directory / safe_name,
                    )
                    st.success(
                        f"저장했습니다: {parameter_path.name}와 {vocabulary_path.name}"
                    )
                except (OSError, ValueError) as error:
                    st.error(f"모델을 저장하지 못했습니다: {error}")

st.markdown("#### 저장된 학습 모델 불러오기")
model_directory = Path(__file__).resolve().parent / "models"
available_checkpoints = sorted(model_directory.glob("*.npz")) if model_directory.exists() else []
if available_checkpoints:
    selected_checkpoint = st.selectbox(
        "체크포인트", available_checkpoints,
        format_func=lambda path: path.name,
        key="small_gpt_checkpoint_choice",
    )
    if st.button("학습 모델 불러오기", key="load_small_gpt_model"):
        try:
            loaded_parameters, loaded_vocabulary = load_checkpoint(selected_checkpoint)
            st.session_state.small_gpt_loaded_model = {
                "parameters": loaded_parameters,
                "vocabulary": loaded_vocabulary,
                "path": selected_checkpoint.name,
            }
            st.success(f"학습된 모델을 불러왔습니다: {selected_checkpoint.name}")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"모델 파일을 읽지 못했습니다: {error}")
else:
    st.caption("저장된 체크포인트가 없습니다. 학습을 마친 뒤 위에서 모델을 저장할 수 있습니다.")

loaded_model = st.session_state.get("small_gpt_loaded_model")
if loaded_model is not None:
    st.success(f"불러온 학습 모델: {loaded_model['path']}")
    try:
        loaded_tokens = tokenize(training_text)
        loaded_ids = [loaded_model["vocabulary"].get(token, 0) for token in loaded_tokens]
        if loaded_ids:
            loaded_prediction = predict_with_parameters(
                loaded_ids,
                loaded_model["parameters"],
                loaded_model["vocabulary"],
                top_k=min(5, len(loaded_model["vocabulary"])),
            )
            st.markdown("**현재 학습 텍스트를 넣었을 때 불러온 모델의 다음 토큰 후보**")
            st.dataframe(
                [{"순위": index + 1, "토큰": token,
                  "확률": float(loaded_prediction.probabilities[token_id])}
                 for index, (token_id, token) in enumerate(zip(
                     loaded_prediction.top_indices, loaded_prediction.top_tokens
                 ))],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("텍스트를 입력하면 불러온 모델의 예측을 표시합니다.")
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"불러온 모델로 예측하지 못했습니다: {error}")

st.divider()
st.caption(
    "1~5단계의 인터랙티브 예시는 무작위 초기 가중치로 동작합니다. "
    "6단계 학습 모델만 SGD로 업데이트되며, 이 교육용 구현은 작은 입력 어휘를 사용합니다."
)
