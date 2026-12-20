"""Run greedy CTC inference with the pinned pretrained Wav2Vec2 phoneme model."""

from itertools import groupby
import json

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from data_tools.manifest import ROOT, SAMPLE_RATE_HZ, atomic_destination
from eval.protocol import dev_rows


MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
MODEL_DIR = ROOT / "data/models/wav2vec2-lv-60-espeak-cv-ft" / REVISION
PREDICTIONS = ROOT / "data/processed/l2arctic_pretrained_predictions.parquet"
DEV_PREDICTIONS = ROOT / "data/processed/l2arctic_pretrained_dev_predictions.parquet"
BATCH_SIZE = 8
MAX_PADDED_SAMPLES = 320_000


def load_audio(row):
    path = ROOT / row.wav_path
    samples, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE_HZ or samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"Expected nonempty 16 kHz mono audio in {path}")
    return samples


def frame_length(samples, config):
    for kernel, stride in zip(config.conv_kernel, config.conv_stride, strict=True):
        samples = (samples - kernel) // stride + 1
    return samples


def ctc_tokens(ids, vocabulary, blank):
    return [vocabulary[index] for index, _ in groupby(ids) if index != blank]


def greedy_decode(frame, model, extractor, vocabulary):
    rows = list(frame.itertuples(index=False))
    if set(vocabulary) != set(range(model.config.vocab_size)):
        raise ValueError("Checkpoint vocabulary does not cover the CTC logits")
    if vocabulary[model.config.pad_token_id] not in {"<pad>", "<blank>"}:
        raise ValueError("The configured CTC blank ID is not a blank token")

    print(f"Running {len(rows):,} clips on {torch.cuda.get_device_name(0)} with FP16 weights", flush=True)
    predictions = {}
    with torch.inference_mode():
        while len(predictions) < len(rows):
            start = len(predictions)
            longest = round(rows[start].duration_s * SAMPLE_RATE_HZ)
            size = min(BATCH_SIZE, max(1, MAX_PADDED_SAMPLES // longest))
            batch = rows[start:start + size]
            audio = [load_audio(row) for row in batch]
            inputs = extractor(audio, sampling_rate=SAMPLE_RATE_HZ, padding=True, return_attention_mask=True, return_tensors="pt")
            logits = model(
                input_values=inputs.input_values.to(device="cuda", dtype=torch.float16),
                attention_mask=inputs.attention_mask.to("cuda"),
            ).logits
            if not torch.isfinite(logits).all().item():
                raise ValueError(f"Non-finite logits for batch starting at {batch[0].utt_id}")
            predicted = logits.argmax(dim=-1).cpu().tolist()
            for row, clip, ids in zip(batch, audio, predicted, strict=True):
                length = frame_length(len(clip), model.config)
                if not 0 < length <= len(ids):
                    raise ValueError(f"Invalid CTC frame length for {row.utt_id}")
                predictions[row.utt_id] = ctc_tokens(ids[:length], vocabulary, model.config.pad_token_id)
            if len(predictions) // 200 > start // 200 or len(predictions) == len(rows):
                print(f"Decoded {len(predictions):,}/{len(rows):,}", flush=True)

    return predictions


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this baseline run")
    if not (MODEL_DIR / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Download {MODEL_ID} at {REVISION} into {MODEL_DIR}")
    vocabulary = {index: token for token, index in json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8")).items()}
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=False, weights_only=True, dtype=torch.float16,
    ).to("cuda").eval()
    predictions = greedy_decode(dev_rows(), model, extractor, vocabulary)
    table = pa.Table.from_pylist([
        {"utt_id": utterance, "ipa_tokens": tokens} for utterance, tokens in sorted(predictions.items())
    ]).replace_schema_metadata({
        b"model_id": MODEL_ID.encode(), b"revision": REVISION.encode(),
        b"decoder": f"greedy CTC, FP16, max {BATCH_SIZE} clips and {MAX_PADDED_SAMPLES} padded samples".encode(),
    })
    with atomic_destination(DEV_PREDICTIONS) as pending:
        pq.write_table(table, pending, compression="zstd")
    print(f"Saved {len(predictions):,} dev IPA sequences to {DEV_PREDICTIONS.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
