"""Inventory and convert the local Speechocean762 Hugging Face Parquet release."""

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_tools.l2arctic_annotations import UNKNOWN_PHONE, map_phone
from data_tools.manifest import MANIFEST_SCHEMA, ROOT, SAMPLE_RATE_HZ, atomic_destination, publish_file
from data_tools.prepare_audio import pcm16_mono_frames


RAW = ROOT / "data/raw/speechocean762/data"
AUDIO = ROOT / "data/interim/speechocean762/wav"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "data/reports"
SPLITS = ("train", "test")
SENTENCE_SCORE_FIELDS = ("accuracy", "completeness", "fluency", "prosodic", "total")


def canonical_phone(raw: str) -> str:
    phone = map_phone(raw)
    if phone.disposition != "phone" or phone.variant:
        raise ValueError(f"Unexpected canonical phone {raw!r}")
    return phone.symbol


def error_record(source, target, offset, word_index, utterance, audit):
    pronounced = source["pronounced-phone"]
    tokens = []
    if pronounced == "<DEL>":
        kind = "deletion"
    elif pronounced.casefold() == "<unk>":
        kind = "unspecified"
        tokens = [UNKNOWN_PHONE]
    else:
        for token in pronounced.split():
            phone = map_phone(token)
            if phone.disposition == "phone":
                tokens.append(phone.detailed_symbol)
            else:
                tokens.append(UNKNOWN_PHONE)
                audit.append((utterance, offset, token, "Token outside ARPAbet stored as UNK"))
        if not tokens:
            raise ValueError(f"Empty replacement annotation for {utterance}")
        kind = "unspecified" if tokens == [target] else "substitution"
        if kind == "unspecified":
            audit.append((utterance, offset, pronounced, "Replacement equals the canonical phone after normalization"))
    perceived = tokens[0].removesuffix("*") if len(tokens) == 1 else None
    return {
        "type": kind, "canonical": target, "perceived": perceived,
        "perceived_variant": any(token.endswith("*") for token in tokens),
        "canonical_index": offset, "perceived_tokens": tokens,
        "raw_label": json.dumps({"word_index": word_index, **source}, ensure_ascii=False),
    }


def read_labels(row, utterance, audit):
    canonical, errors, word_scores = [], [], []
    for word_index, word in enumerate(row["words"]):
        start = len(canonical)
        phones = [canonical_phone(phone) for phone in word["phones"]]
        accuracy = word["phones-accuracy"]
        if not phones or len(phones) != len(accuracy) or any(not 0 <= score <= 2 for score in accuracy):
            raise ValueError(f"Phone scores do not match the canonical phones for {utterance}")
        word_scores.append({
            "text": word["text"], "accuracy": word["accuracy"], "stress": word["stress"],
            "total": word["total"], "phone_start": start, "phone_accuracy": accuracy,
        })

        by_index = {error["index"]: error for error in word["mispronunciations"]}
        if len(by_index) != len(word["mispronunciations"]) or by_index.keys() != {
            index for index, score in enumerate(accuracy) if score < 0.5
        }:
            raise ValueError(f"Sparse replacement indices do not match the low-scored phones for {utterance}")
        for index, error in sorted(by_index.items()):
            if canonical_phone(error["canonical-phone"]) != phones[index]:
                raise ValueError(f"Sparse replacement targets the wrong canonical phone for {utterance}")
            errors.append(error_record(error, phones[index], start + index, word_index, utterance, audit))
        canonical.extend(phones)

    if not canonical:
        raise ValueError(f"No scored phones for {utterance}")
    scores = {**{field: row[field] for field in SENTENCE_SCORE_FIELDS}, "words": word_scores}
    return canonical, errors, scores


def extract_wav(clip, target: Path, *, force_audio: bool = False) -> int:
    payload = clip["bytes"]
    if not payload:
        raise ValueError(f"Missing embedded audio for {target.name}")
    frames = pcm16_mono_frames(BytesIO(payload), SAMPLE_RATE_HZ)
    if force_audio or not target.is_file() or target.read_bytes() != payload:
        with atomic_destination(target) as pending:
            pending.write_bytes(payload)
    return frames


def convert_split(split, rows, speakers, audit, ids, *, force_audio: bool = False):
    shards = sorted(RAW.glob(f"{split}-*.parquet"))
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128):
            for source in batch.to_pylist():
                speaker, filename = source["speaker"], source["audio"]["path"]
                if not re.fullmatch(r"[0-9]+", speaker) or not re.fullmatch(r"[0-9]+\.wav", filename):
                    raise ValueError(f"Unexpected speaker ID or WAV filename for split {split}")
                utterance = f"speechocean762/{speaker}/{Path(filename).stem}"
                gender = source["gender"].upper()
                profile = (split, gender, source["age"])
                if speakers.setdefault(speaker, profile) != profile:
                    raise ValueError(f"Speaker {speaker} crosses splits or has inconsistent metadata")
                transcript = source["text"].strip()
                if utterance in ids or not transcript:
                    raise ValueError(f"Duplicate utterance or empty transcript for {utterance}")
                ids.add(utterance)

                canonical, errors, scores = read_labels(source, utterance, audit)
                target = AUDIO / speaker / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                frames = extract_wav(source["audio"], target, force_audio=force_audio)
                rows.append({
                    "utt_id": utterance, "source": "speechocean762", "speaker": speaker,
                    "l1": "Mandarin", "gender": gender, "transcript": transcript,
                    "wav_path": target.relative_to(ROOT).as_posix(), "sample_rate_hz": SAMPLE_RATE_HZ,
                    "duration_s": frames / SAMPLE_RATE_HZ, "annotated": True, "perceived_complete": False,
                    "canonical_phones": canonical, "errors": errors, "split": split, "scores": scores,
                })


def inventory_report(rows, speakers, audit):
    lines = [
        "# Speechocean762 inventory", "",
        "This report covers the two local Hugging Face Parquet shards. All clips have transcripts and human scores. "
        "The embedded WAVs were verified as 16 kHz mono PCM16 and extracted without resampling.", "",
        "| Split | Speakers | Under 18 | Adults | WAVs | Scored | Hours | Clip min / median / max (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in (*SPLITS, "total"):
        group = [row for row in rows if split == "total" or row["split"] == split]
        ages = [speakers[speaker][2] for speaker in {row["speaker"] for row in group}]
        children = sum(age < 18 for age in ages)
        durations = [row["duration_s"] for row in group]
        lines.append(
            f"| {split} | {len(ages)} | {children} | {len(ages) - children} | {len(group):,} | "
            f"{sum(row['annotated'] for row in group):,} | {sum(durations) / 3600:.3f} | "
            f"{min(durations):.3f} / {median(durations):.3f} / {max(durations):.3f} |"
        )

    errors = [event for row in rows for event in row["errors"]]
    types = Counter(event["type"] for event in errors)
    lines.extend([
        "", "## Label coverage", "",
        f"- {sum(len(row['canonical_phones']) for row in rows):,} scored canonical phone positions.",
        f"- {len(errors):,} sparse error records across {sum(bool(row['errors']) for row in rows):,} clips. "
        f"The records include {types['substitution']:,} substitutions, {types['deletion']:,} explicit deletions, "
        f"and {types['unspecified']:,} unspecified errors.",
        f"- {sum(len(event['perceived_tokens']) > 1 for event in errors):,} records with multiple perceived phones "
        "at a single canonical position are kept as token lists.",
        "- Sparse errors use zero-based indices into the utterance's canonical sequence. Timing and full perceived "
        "sequences are null because the source supplies scores and sparse labels. An empty error list means there are "
        "no explicit low-score records for that clip.", "",
        "| Utterance | Canonical position | Raw token | Conversion note |",
        "|---|---:|---|---|",
    ])
    lines.extend(f"| `{utterance}` | {index} | `{raw}` | {note} |" for utterance, index, raw, note in audit)
    lines.extend([
        "", "## By speaker", "",
        "| Speaker | Split | Gender | Age | WAVs | Scored | Minutes | Sparse errors |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker"]].append(row)
    for speaker, (split, gender, age) in sorted(speakers.items()):
        group = by_speaker[speaker]
        lines.append(
            f"| {speaker} | {split} | {gender} | {age} | {len(group)} | {sum(row['annotated'] for row in group)} | "
            f"{sum(row['duration_s'] for row in group) / 60:.2f} | {sum(len(row['errors']) for row in group)} |"
        )
    return "\n".join(lines) + "\n"


def build(*, force_audio: bool = False):
    rows, audit, speakers, ids = [], [], {}, set()
    for split in SPLITS:
        previous_count = len(rows)
        print(f"Checking and extracting the Speechocean762 {split} split", flush=True)
        convert_split(split, rows, speakers, audit, ids, force_audio=force_audio)
        count = len(rows) - previous_count
        if count != 2500 or sum(profile[0] == split for profile in speakers.values()) != 125:
            raise ValueError(f"Unexpected row or speaker count in the {split} split")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="speechocean762-", dir=ROOT / "data") as temporary:
        manifest = Path(temporary) / "speechocean762_manifest.parquet"
        report = Path(temporary) / "speechocean762_inventory.md"
        pq.write_table(pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA), manifest, compression="zstd")
        loaded = pd.read_parquet(manifest)
        if (
            loaded.groupby("split").size().to_dict() != dict.fromkeys(SPLITS, 2500)
            or not loaded["utt_id"].is_unique or loaded["speaker"].nunique() != 250
            or loaded.groupby("speaker")["split"].nunique().max() != 1
            or not loaded["sample_rate_hz"].eq(SAMPLE_RATE_HZ).all()
            or loaded["scores"].isna().any() or loaded["perceived_phones"].notna().any()
        ):
            raise ValueError("Speechocean762 manifest failed the Parquet readback checks")
        report.write_text(inventory_report(rows, speakers, audit), encoding="utf-8")
        publish_file(manifest, PROCESSED)
        publish_file(report, REPORTS)
    print(f"Verified {len(rows):,} rows, {len(speakers)} speakers, and no train/test speaker overlap")


if __name__ == "__main__":
    build()
