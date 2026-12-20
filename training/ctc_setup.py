"""Prepare gold L2-ARCTIC targets and initialize the 39-phone CTC model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from data_tools.l2arctic_annotations import ARPABET_39, UNKNOWN_PHONE
from data_tools.manifest import ROOT, atomic_destination, publish_file
from eval.pretrained_phonemes import MODEL_DIR, MODEL_ID, REVISION
from eval.protocol import MANIFEST, TRAIN_SPEAKERS


BLANK_ID = 0
CTC_LABELS = ("<blank>", *ARPABET_39)
PHONE_IDS = {phone: index for index, phone in enumerate(CTC_LABELS)}
SEED = 42
TARGETS = ROOT / "data/processed/l2arctic_ctc_train.parquet"
INITIAL_MODEL = ROOT / "data/models/l2arctic-ctc-arpabet39-init"


def prepare_targets():
    gold = pd.read_parquet(
        MANIFEST, filters=[("split", "=", "train"), ("annotated", "=", True)],
        columns=["utt_id", "speaker", "wav_path", "perceived_phones", "perceived_complete"],
    )
    if len(gold) != 1800 or set(gold["speaker"]) != TRAIN_SPEAKERS or not gold["utt_id"].is_unique:
        raise ValueError("Expected the frozen set of 1,800 annotated training clips")
    rows = []
    for row in gold.itertuples(index=False):
        phones = list(row.perceived_phones)
        unknown = UNKNOWN_PHONE in phones
        if bool(row.perceived_complete) == unknown:
            raise ValueError(f"The perceived label flags disagree for {row.utt_id}")
        if unknown:
            continue
        if not phones or set(phones) - set(ARPABET_39):
            raise ValueError(f"Invalid perceived training phone in {row.utt_id}")
        rows.append({"utt_id": row.utt_id, "speaker": row.speaker, "wav_path": row.wav_path,
                     "target_phones": phones, "labels": [PHONE_IDS[phone] for phone in phones]})
    with atomic_destination(TARGETS) as pending:
        pq.write_table(pa.Table.from_pylist(rows), pending, compression="zstd")
    print(f"Prepared {len(rows):,} CTC training clips and excluded {len(gold) - len(rows):,} with UNK", flush=True)


def initialize_model():
    metadata = INITIAL_MODEL / "initialization.json"
    if metadata.is_file():
        if all((INITIAL_MODEL / name).is_file() for name in ("config.json", "model.safetensors", "preprocessor_config.json")):
            print(f"Found initialized checkpoint at {INITIAL_MODEL.relative_to(ROOT)}", flush=True)
            return
        raise ValueError(f"Incomplete initialized checkpoint in {INITIAL_MODEL}")

    model = Wav2Vec2ForCTC.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=False, weights_only=True, dtype=torch.float32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        new_head = torch.nn.Linear(model.lm_head.in_features, len(CTC_LABELS))
        torch.nn.init.normal_(new_head.weight, std=model.config.initializer_range)
        torch.nn.init.zeros_(new_head.bias)
    model.lm_head = new_head
    model.config.vocab_size = len(CTC_LABELS)
    model.config.pad_token_id = BLANK_ID
    model.config.bos_token_id = None
    model.config.eos_token_id = None
    model.config.id2label = dict(enumerate(CTC_LABELS))
    model.config.label2id = PHONE_IDS

    torch.set_num_threads(4)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 16_000)).logits
    if logits.shape[-1] != 40 or not torch.isfinite(logits).all():
        raise RuntimeError("The initialized model failed its synthetic-audio forward check")

    INITIAL_MODEL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ctc-init-", dir=ROOT / "data") as temporary:
        stage = Path(temporary)
        model.save_pretrained(stage, safe_serialization=True)
        Wav2Vec2FeatureExtractor.from_pretrained(MODEL_DIR, local_files_only=True).save_pretrained(stage)
        for file in sorted(stage.iterdir()):
            publish_file(file, INITIAL_MODEL)
    with atomic_destination(metadata) as pending:
        pending.write_text(json.dumps({"source_model": MODEL_ID, "revision": REVISION, "head_seed": SEED,
                                       "blank_id": BLANK_ID, "labels": PHONE_IDS}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved the pretrained encoder and new 40-output head at {INITIAL_MODEL.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    prepare_targets()
    initialize_model()
