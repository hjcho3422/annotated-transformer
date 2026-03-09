# Transformer 코드 구조 가이드

`transformer.py` 파일의 전체 구조를 설명합니다.
원본은 Harvard NLP의 "The Annotated Transformer" 프로젝트이며,
논문 "Attention is All You Need"의 구현체입니다.

---

## 1. Model Architecture - Classes

Transformer 모델을 구성하는 클래스들입니다.
작은 부품부터 큰 구조 순서로 배치되어 있습니다.

| 클래스 | 설명 |
|---|---|
| `LayerNorm` | 레이어 정규화. 각 레이어 출력의 평균과 분산을 정규화하여 학습 안정성을 높임 |
| `SublayerConnection` | 잔차 연결(Residual Connection) + LayerNorm. 입력을 서브레이어에 통과시킨 후 원래 입력과 더함 |
| `MultiHeadedAttention` | 멀티헤드 어텐션. 입력을 h개의 헤드로 분할하여 병렬로 어텐션을 수행한 뒤 결합 |
| `PositionwiseFeedForward` | 위치별 피드포워드 네트워크. 두 개의 Linear 레이어 사이에 ReLU 활성화 함수 적용 |
| `EncoderLayer` | 인코더 레이어 1개. Self-Attention + FeedForward로 구성 |
| `DecoderLayer` | 디코더 레이어 1개. Self-Attention + Encoder-Decoder Attention + FeedForward로 구성 |
| `Encoder` | 인코더 스택. EncoderLayer를 N개(기본 6개) 쌓은 구조 |
| `Decoder` | 디코더 스택. DecoderLayer를 N개(기본 6개) 쌓은 구조 |
| `Embeddings` | 토큰 임베딩. 정수 토큰 ID를 d_model 차원의 벡터로 변환 |
| `PositionalEncoding` | 위치 인코딩. sin/cos 함수를 사용하여 토큰의 위치 정보를 임베딩에 추가 |
| `Generator` | 출력 생성기. 디코더 출력을 어휘 크기의 로그 확률 분포로 변환 (Linear + log_softmax) |
| `EncoderDecoder` | Transformer 전체 모델. Encoder, Decoder, Embedding, Generator를 조합한 최상위 클래스 |

---

## 2. Model Architecture - Functions

모델 구축에 사용되는 함수들입니다.

| 함수 | 설명 |
|---|---|
| `clones(module, N)` | 주어진 모듈을 deepcopy하여 N개의 동일한 레이어 리스트를 생성 |
| `attention(query, key, value, mask, dropout)` | Scaled Dot-Product Attention 계산. QK^T / sqrt(d_k) → softmax → V 곱셈 |
| `subsequent_mask(size)` | 디코더용 마스크 생성. 미래 위치의 토큰을 볼 수 없도록 상삼각 행렬로 차단 |
| `make_model(src_vocab, tgt_vocab, N, d_model, d_ff, h, dropout)` | 하이퍼파라미터로부터 전체 Transformer 모델을 조립하고 Xavier 초기화를 적용 |

---

## 3. Training - Classes

학습에 필요한 데이터 처리, 손실 계산, 상태 관리 클래스들입니다.

| 클래스 | 설명 |
|---|---|
| `Batch` | 학습용 배치 객체. src/tgt 텐서와 패딩 마스크, 미래 토큰 마스크를 함께 관리 |
| `TrainState` | 학습 상태 추적. 현재 스텝, 누적 스텝, 처리한 샘플/토큰 수를 기록 |
| `LabelSmoothing` | 레이블 스무딩. 정답에 100% 확률을 주지 않고 일부를 다른 단어에 분배하여 과적합 방지 |
| `SimpleLossCompute` | 손실 계산기. Generator로 예측 확률을 만든 뒤 criterion(KL Divergence)으로 손실 계산 |
| `DummyOptimizer` | 평가(eval) 모드에서 사용하는 빈 옵티마이저. 파라미터를 업데이트하지 않음 |
| `DummyScheduler` | 평가(eval) 모드에서 사용하는 빈 스케줄러. 학습률을 변경하지 않음 |

---

## 4. Training - Functions

학습 루프와 관련 유틸리티 함수들입니다.

| 함수 | 설명 |
|---|---|
| `rate(step, model_size, factor, warmup)` | 학습률 스케줄 계산. warmup 구간에서 선형 증가 후 step^(-0.5)으로 감소 |
| `run_epoch(data_iter, model, loss_compute, optimizer, scheduler, ...)` | 1 에폭 학습/평가 실행. 배치 단위로 forward → loss → backward → optimizer step 수행 |
| `data_gen(V, batch_size, nbatches)` | 합성 데이터 생성기. copy task용 랜덤 데이터를 만들어 모델 동작 검증에 사용 |

---

## 5. Inference Functions

모델 추론(예측) 관련 함수들입니다.

| 함수 | 설명 |
|---|---|
| `greedy_decode(model, src, src_mask, max_len, start_symbol)` | 탐욕적 디코딩. 매 스텝마다 가장 확률이 높은 단어를 선택하여 번역 생성 |
| `inference_test()` | 미학습 모델로 추론 테스트. 1~10 입력에 대한 예측 결과 출력 |
| `run_tests()` | inference_test를 10회 반복 실행 |
| `example_simple_model()` | copy task로 모델 학습 후 greedy decode 결과를 확인하는 간단한 예제 |

---

## 6. Data Pipeline Functions

실제 번역 데이터(Multi30k 독일어-영어)를 로드하고 전처리하는 함수들입니다.

| 함수 | 설명 |
|---|---|
| `is_interactive_notebook()` | 노트북 환경인지 확인 |
| `show_example(fn, args)` | 노트북 환경에서만 예제 함수를 실행하고 결과를 반환 |
| `execute_example(fn, args)` | 노트북 환경에서만 예제 함수를 실행 (반환값 없음) |
| `load_tokenizers()` | spacy 독일어/영어 토크나이저를 로드 (없으면 자동 다운로드) |
| `tokenize(text, tokenizer)` | spacy 토크나이저로 텍스트를 토큰 리스트로 분리 |
| `yield_tokens(data_iter, tokenizer, index)` | 데이터셋에서 토큰을 순회하며 생성 (어휘 구축용) |
| `build_vocabulary(spacy_de, spacy_en)` | Multi30k 데이터셋으로 독일어/영어 어휘 사전 구축 |
| `load_vocab(spacy_de, spacy_en)` | 어휘 사전을 로드하거나, 없으면 새로 구축하여 저장 |
| `collate_batch(batch, ...)` | 배치 내 문장들을 토큰화 → 인덱싱 → 패딩하여 동일 길이 텐서로 변환 |
| `create_dataloaders(device, vocab_src, vocab_tgt, ...)` | Multi30k 데이터셋으로 학습/검증 DataLoader 생성 (분산 학습 지원) |

---

## 7. Training Pipeline Functions

실제 모델 학습을 실행하는 함수들입니다.

| 함수 | 설명 |
|---|---|
| `train_worker(gpu, ngpus_per_node, ...)` | 단일 GPU에서 모델 학습 실행. 에폭 루프, 체크포인트 저장, 검증 수행 |
| `train_distributed_model(vocab_src, vocab_tgt, ...)` | 다중 GPU 분산 학습. mp.spawn으로 각 GPU에 train_worker를 할당 |
| `train_model(vocab_src, vocab_tgt, ...)` | 분산/단일 GPU 설정에 따라 적절한 학습 함수를 호출 |
| `load_trained_model()` | 학습된 모델을 로드하거나, 모델 파일이 없으면 학습부터 실행 |
| `check_outputs(valid_dataloader, model, ...)` | 검증 데이터로 번역 결과를 출력. 입력/정답/모델 출력을 비교 |
| `average(model, models)` | 여러 체크포인트의 파라미터를 평균내어 앙상블 효과를 구현 |

---

## 전체 흐름 요약

```
[입력 토큰]
    ↓
Embeddings + PositionalEncoding     ← 섹션 1
    ↓
Encoder (EncoderLayer × N)          ← 섹션 1
    ↓ (memory)
Decoder (DecoderLayer × N)          ← 섹션 1
    ↓
Generator (Linear + log_softmax)    ← 섹션 1
    ↓
[출력 확률 분포]
    ↓
LabelSmoothing + SimpleLossCompute  ← 섹션 3
    ↓
run_epoch (backward + optimizer)    ← 섹션 4
    ↓
greedy_decode (추론)                ← 섹션 5
```
