"""Score a local 39-phone CTC checkpoint on dev or reserve the one final test run."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from data_tools.manifest import ROOT, atomic_destination
from eval.dual_scoring import score, write_report
from eval.pretrained_phonemes import greedy_decode
from eval.protocol import DEV_DIR, FINAL_LOCK, VERSION, dev_rows, open_final_test, record_final_result
from training.ctc_setup import BLANK_ID, CTC_LABELS


def checkpoint_digest(path):
    weights = sorted(path.glob("model*.safetensors"))
    if not weights:
        raise ValueError(f"Expected saved safetensors weights in {path}")
    config = [path / name for name in ("config.json", "preprocessor_config.json")]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        config.append(index)
    digest = hashlib.sha256()
    for file in [*config, *weights]:
        with file.open("rb") as handle:
            digest.update(file.name.encode())
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--final", action="store_true", help="Reserve the single final test run for this dev-scored checkpoint")
    args = parser.parse_args()
    if args.final and FINAL_LOCK.exists():
        raise RuntimeError(f"The final test has already been reserved. See {FINAL_LOCK}.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen FP16 decoding setup")
    checkpoint = checkpoint_digest(args.checkpoint)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(
        args.checkpoint, local_files_only=True, use_safetensors=True, dtype=torch.float16,
    ).to("cuda").eval()
    vocabulary = dict(enumerate(CTC_LABELS))
    if model.config.id2label != vocabulary or model.config.pad_token_id != BLANK_ID:
        raise ValueError("Checkpoint does not use the frozen 39-phone CTC vocabulary and blank")
    if checkpoint_digest(args.checkpoint) != checkpoint:
        raise RuntimeError("Checkpoint files changed during loading")

    split = "test" if args.final else "validation"
    frame = open_final_test(checkpoint) if args.final else dev_rows()
    metrics = score(frame, greedy_decode(frame, model, extractor, vocabulary))
    report_dir = ROOT / "data/reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    filename = "l2arctic_final_test.md" if args.final else f"l2arctic_ctc_dev_{checkpoint[:12]}.md"
    report = report_dir / filename
    write_report(report, f"CTC evaluation for checkpoint {checkpoint[:12]}", split, metrics)
    if args.final:
        record_final_result(checkpoint, report)
    else:
        DEV_DIR.mkdir(parents=True, exist_ok=True)
        receipt = {"protocol": VERSION, "checkpoint": checkpoint, "split": split, "metrics": metrics}
        with atomic_destination(DEV_DIR / f"{checkpoint}.json") as pending:
            pending.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(frame):,} clips with both methods. Report: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
