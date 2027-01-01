"""Write down every turn with one recognizer (HEAR_DEVICE, default cpu); resumable, one output file per recording.

usage: hear_turns.py whisper|qwen WORK_DIR MODEL_DIR [video ids]
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR, BATCH = 16000, 4
DEVICE = os.environ.get("HEAR_DEVICE", "cpu")
DTYPE = torch.float32 if DEVICE == "cpu" else torch.float16


def whisper(model_dir):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=DTYPE).to(DEVICE).eval()
    languages = {v: k[2:-2] for k, v in model.generation_config.lang_to_id.items()}

    def hear(clips):
        x = processor(clips, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            encoded = model.get_encoder()(x.input_features.to(DEVICE, DTYPE))
            spoken = model.detect_language(encoder_outputs=encoded)
            ids = model.generate(encoder_outputs=encoded, attention_mask=x.attention_mask.to(DEVICE), max_new_tokens=200,
                                 task="transcribe", language=[languages[int(i)] for i in spoken])
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        return [{"lang": languages[int(i)], "text": t.strip()} for i, t in zip(spoken, texts)]

    return hear


def qwen(model_dir):
    sys.path.insert(0, os.environ["QWEN_ASR_ROOT"])
    from qwen_asr import Qwen3ASRModel
    small = {}
    if DEVICE != "cpu":
        from transformers import BitsAndBytesConfig
        small = {"quantization_config": BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["audio_tower", "lm_head"])}
    model = Qwen3ASRModel.from_pretrained(model_dir, dtype=DTYPE, device_map=DEVICE, **small,
                                          max_inference_batch_size=BATCH, max_new_tokens=200)
    loop = asyncio.new_event_loop()

    def hear(clips):
        return [{"lang": r.language, "text": r.text.strip()} for r in loop.run_until_complete(model.transcribe([(c, SR) for c in clips]))]

    return hear


def main():
    kind, data, model_dir, wanted = sys.argv[1], Path(sys.argv[2]), sys.argv[3], set(sys.argv[4:])
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
    hear = {"whisper": whisper, "qwen": qwen}[kind](model_dir)
    (data / "heard").mkdir(exist_ok=True)
    idle = 0
    while True:
        todo = [p for p in sorted((data / "turns").glob("*.json"))
                if (not wanted or p.stem in wanted) and not (data / "heard" / f"{p.stem}.{kind}.json").exists()]
        if not todo:
            if wanted or (data / "turns" / "DONE").exists() or idle > 120:
                break
            idle += 1
            time.sleep(10)
            continue
        idle = 0
        for path in todo:
            began = time.time()
            turns = json.loads(path.read_text())["turns"]
            audio = sf.read(str(data / "audio" / f"{path.stem}.wav"), dtype="float32")[0]
            clips = [np.ascontiguousarray(audio[int(a * SR):int(b * SR)]) for a, b in turns]
            order = sorted(range(len(clips)), key=lambda i: len(clips[i]))
            heard = [None] * len(clips)
            for k in range(0, len(order), BATCH):
                part = order[k:k + BATCH]
                for i, r in zip(part, hear([clips[i] for i in part])):
                    heard[i] = r
            (data / "heard" / f"{path.stem}.{kind}.json").write_text(json.dumps(heard, ensure_ascii=False))
            print(path.stem, len(clips), round(time.time() - began, 1), flush=True)
    print("FINISHED", flush=True)


main()
