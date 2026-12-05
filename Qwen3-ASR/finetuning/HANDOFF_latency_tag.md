# 핸드오프 — 지연 태그로 `<SEG>` 밀도를 조절하는 모델 (1회 학습)

## 목표

지금은 지연(얼마나 잘게 끊는가)이 학습 때 고른 점수 임계값 θ 에 굳어 있다. θ 를 바꾸려면 데이터를
다시 만들고 약 17시간 다시 학습해야 한다. 이 실험은 **입력에 지연 태그를 붙여 한 모델이 여러 θ 를
흉내 내게** 할 수 있는지 본다. 같은 가중치 전체가 태그를 보고 `<SEG>` 를 더 내거나 덜 낸다 —
지연별 어댑터를 따로 두는 방식이 아니다.

성공하면 사용자가 요청마다 지연을 고를 수 있고, θ 를 바꿀 때 재학습이 필요 없다.

## 출발점 (현재 모델, t91)

- 모델: `Qwen3-ASR-1.7B-en-covost2-vox-mix-t91-merged` — 체인 `run_covost2_vox_mix_chain.sh` 를 `THETA=91` 로.
- 시작 가중치: `Qwen3-ASR-1.7B-lora-ready`. 공식 `Qwen/Qwen3-ASR-1.7B` 와 텐서 708개 중 707개가 같고,
  `embed_tokens` 의 `<SEG>`(id 151705) 행 하나만 다르다. 여기에 새 LoRA(r=128, alpha=256)를 올렸다.
- 데이터: 21,719행 / 42.6시간 (CoVoST2 20,000행 22.0h + VoxPopuli 30~60초 창 1,719행 20.5h), 미완결 47.8%,
  학습 때 무음 1,085행 추가. 3에폭 558스텝, GB10 에서 학습 16시간 33분.
- 라벨: gpt-5-mini 판정기(`judge44/best_prompt.txt`)가 **단어 사이마다 0~100 점수**를 단 파일이 있다.
  θ 를 바꿔 다시 만드는 데 API 비용이 들지 않는다.
  - `data/CoVoST2-en/labels/cv_train20k_b6.jsonl`, `cv_val1k_b6.jsonl`
  - `data/VoxPopuli-en/labels/vp_b6.jsonl`
- 평가(경계 예측, 판정기 참조 θ=91, CoVoST2 test 2,987발화, 무음 트림 오디오):
  오프라인 P 0.757 / R 0.662 / F1 0.707, WER 7.0%. 판정기끼리 일치도 F1 0.707.
  상세는 `evaluation/ast/seg_boundary_eval.py` docstring 과 보고서.

## 어떤 θ 를 넣나

θ 스윕(`data/theta/sweep_both.txt`, CoVoST2 500 + VoxPopuli 500문장)의 의미 있는 세 점을 권한다.

| 태그 | θ | `<SEG>`당 어절 (스윕) | 근거 |
|---|---|---|---|
| low | 88 | 4.40 | H_set(STAMP 계열) 엘보우 |
| mid | 91 | 5.14 | QE 엘보우, 현재 모델 |
| high | 96 | 6.71 | 이전 5차 모델 지연 재현값 (`theta_mix.txt`) |

## 1. θ 별 학습 데이터 만들기 (API 0, GPU 약 1.5시간)

t91 산출물은 이미 있다(`data/VoxPopuli-en/sft_t91/`, `data/CoVoST2-en/train_t91*.jsonl`,
`split_audio_t91/` 등). t88, t96 만 만들면 된다. 체인의 1·2단계만 필요하므로 그 명령을 θ 마다 직접 돈다
(체인을 그대로 돌리면 3단계 믹스와 5단계 학습까지 가서 `data/CoVoST2-VoxPopuli-mix/` 를 덮어쓴다):

```bash
# run_covost2_vox_mix_chain.sh 의 [1/6] 조립 + [2/6] 미완결 분할, THETA 만 바꿔서 (저장소 루트에서)
THETA=88   # 그다음 96
U=Qwen3-ASR/finetuning/utils
C=Qwen3-ASR/finetuning/data/CoVoST2-en
V=Qwen3-ASR/finetuning/data/VoxPopuli-en
python -u $V/build_sft.py \
  --labels $V/labels/vp_b6.jsonl --score-threshold $THETA --chunk-boundary seg --out-dir $V/sft_t$THETA
python -u $U/build_sft_covost_judge.py --labels $C/labels/cv_train20k_b6.jsonl --score-threshold $THETA --out $C/train_t$THETA.jsonl
python -u $U/build_sft_covost_judge.py --labels $C/labels/cv_val1k_b6.jsonl   --score-threshold $THETA --out $C/val1k_t$THETA.jsonl
# 이어서 make_incomplete_splits.py 네 번 (인자는 체인 [2/6] 그대로). 강제정렬이라 θ 당 약 40분.
```

**tmux 로 돌린다** (`.claude/rules/long-jobs-in-tmux.md`). 순서는 PID 가 아니라 완료 마커로 잡는다.

## 2. 태그 붙인 믹스 조립 (새 스크립트 필요)

권하는 방식: **원본 발화마다 θ 하나를 무작위로 고른다** (seed 고정, 세 θ 균등). 그 θ 의 행(완결 또는
미완결 그대로)을 가져오고 `prompt` 에 태그를 단다. 행 수가 21,719 로 지금과 같아 학습 시간이 그대로다.

대안: 모든 발화를 세 θ 로 다 넣는다 → 행 3배, 학습 약 50시간. 같은 오디오에 정답만 다른 짝을 직접
보여 줘서 태그 대비가 더 분명할 수 있다. 1차는 권하는 방식으로 하고 태그가 안 먹으면 이쪽을 시도한다.

`build_mix_covost_vox.py` 를 본떠 만들되 위생 검사(60초 초과 제거, `<SEG:n>` 잔재 0, 오디오 존재)를 그대로 둔다.
검증셋도 같은 방식으로 태그를 섞는다.

### 태그 형식

- **`prompt` 필드(시스템 메시지)에 평문으로** 넣는다. 예: `"SEG latency: low"` / `mid` / `high`.
  `qwen3_asr_sft.py` 가 행마다 `prompt` 를 읽어 system 메시지로 넣는다(`build_prefix_messages`).
- **새 특수 토큰을 만들지 않는다.** 어휘 크기가 바뀌면 `<SEG>` 임베딩 함정과 같은 종류의 문제가 생긴다
  (메모리 `seg-embedding-warmstart-workflow`).
- 정답 텍스트(`language English<asr_text>…`)는 건드리지 않는다.

## 3. 학습 (API 0, GB10 약 17시간)

체인 [5/6] 과 같은 하이퍼파라미터, `--model_path ./Qwen3-ASR-1.7B-lora-ready` 에서 **새 LoRA**.
`--resume`/`--adapter_path` 로 t91 위에 이어 붙이지 않는다 — `<SEG>` 임베딩이 base 값으로 리셋된다.

**고쳐야 할 곳 하나:** 무음 행은 `qwen3_asr_sft.py` 에서 `default_prompt = raw_ds["train"][0]["prompt"]`
로 **첫 행의 프롬프트 하나**를 받는다(671~695행). 그대로 두면 무음이 전부 한 태그로만 들어간다.
무음 행마다 태그를 무작위로 고르게 고친다 (무음의 정답은 어차피 빈 문자열이다).

## 4. 평가 (API 0)

`evaluation/ast/seg_boundary_eval.py` 를 그대로 쓰되 `gen` 에 컨텍스트(태그) 인자를 추가해야 한다.
지금은 `asr._infer_asr([""], ...)` 로 빈 컨텍스트를 넘긴다.

오디오는 **무음 트림본**을 쓴다: `evaluation/ast/results/seg_boundary/covost2-vox-mix-t91/trim30/audio/`
(논문 평가와 같은 `top_db=30`). 원본 클립을 쓰면 첫 1초 무음 때문에 숫자가 오염된다.

태그마다 오프라인 생성 1회(약 15분) 후:

1. **밀도가 태그를 따르나** — `<SEG>`당 어절이 low < mid < high 로 단조이고, 각 θ 의 학습 데이터 밀도에 가까운가.
2. **각 태그가 자기 θ 의 판정기 기준을 따르나** — 참조를 그 태그의 θ 로 만들어 채점한다
   (`score --theta 88|91|96`, 참조 라벨 `full_judge44/labels/best.jsonl`).
3. **mid 가 현재 t91 모델보다 나빠지지 않았나** — θ=91 기준 F1 0.707, WER 7.0% 와 비교.

판단 기준(제안): 1이 단조이고, 2에서 태그별 F1 이 0.68 이상, 3에서 F1 하락 0.02 이내면 성공.
태그를 무시하고 셋 다 같은 밀도가 나오면 실패 — 위 "대안"(3배 데이터)으로 간다.

스트리밍(평가 서버 1초 청크)까지 보려면 서버가 ASR 컨텍스트를 클라이언트에서 받아야 한다. 지금 서버는
슬롯을 만들 때 `context` 를 빈 값으로 넘긴다(`_new_stream_slot`). `start` 메시지에 태그 필드를 추가하는
작업이 필요하다. 서버 파일은 CRLF 다 (`.claude/rules/crlf-files.md`).

## 함정 (이번 세션에서 실제로 밟은 것)

- vLLM 에 `--model` 을 **상대 경로**로 주면 HF 저장소 이름으로 읽고 죽는다. 절대 경로로.
- 평가 manifest 의 `duration` 은 실제 파일 길이와 맞아야 한다. 다른 머신 manifest 값을 쓰면 클라이언트가
  오디오 앞부분만 보낸다.
- vLLM 을 쓰는 스크립트는 `if __name__ == "__main__":` 가드가 있어야 한다 (spawn 이 스크립트를 다시 실행한다).
- GPU 를 쓰기 전에 다른 사람의 시간 민감한 작업이 도는지 확인한다.

## 비용과 시간

API 비용 0 (라벨은 이미 있다). GPU: 데이터 약 1.5시간 + 학습 약 17시간 + 평가 태그당 약 15분.
