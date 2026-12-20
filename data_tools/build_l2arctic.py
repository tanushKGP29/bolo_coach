"""Build and check the L2-ARCTIC v5.0 read-speech manifest."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_tools.l2arctic_annotations import (
    ARPABET_39, ERROR_TYPES, UNKNOWN_PHONE, ParsedPhones, map_phone, parse_phones,
)
from data_tools.manifest import MANIFEST_SCHEMA, ROOT, SAMPLE_RATE_HZ, publish_file
from data_tools.prepare_audio import pcm16_mono_frames, resample_wav


RAW = ROOT / "data/raw/l2arctic_release_v5.0"
AUDIO = ROOT / "data/interim/l2arctic_release_v5.0"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "data/reports"
DEFAULT_SPLITS = Path(__file__).with_name("l2arctic_splits.json")
PUBLISHED_SPLIT = "published-2104.08428"
RELEASE_ERRORS = {"substitution": 14098, "deletion": 3420, "addition": 1092}
RELEASE_ROWS = re.compile(r"^\|([A-Z]+)\|([MF])\|([A-Za-z]+)\|(\d+)\|(\d+)\|", re.M)


@dataclass
class SpeakerInventory:
    speaker: str
    gender: str
    l1: str
    wavs: dict[str, Path]
    transcripts: dict[str, Path]
    alignments: dict[str, Path]
    annotations: dict[str, Path]
    durations: dict[str, float]
    raw_durations: dict[str, float]


def inventory_speaker(release_row, *, force_audio: bool = False) -> SpeakerInventory:
    speaker, gender, l1, wav_count, annotation_count = release_row
    folder = RAW / speaker
    wavs = {path.stem: path for path in sorted((folder / "wav").glob("*.wav"))}
    transcripts = {path.stem: path for path in (folder / "transcript").glob("*.txt")}
    alignments = {path.stem: path for path in (folder / "textgrid").glob("*.TextGrid")}
    annotations = {path.stem: path for path in (folder / "annotation").glob("*.TextGrid")}
    for label, files in (("transcripts", transcripts), ("forced alignments", alignments)):
        missing, extra = wavs.keys() - files.keys(), files.keys() - wavs.keys()
        if missing or extra:
            raise ValueError(f"{speaker} {label} mismatch. Missing {sorted(missing)}. Extra {sorted(extra)}.")
    if (len(wavs), len(annotations)) != (int(wav_count), int(annotation_count)) or annotations.keys() - wavs.keys():
        raise ValueError(f"{speaker} WAV or manual annotation counts do not match the release README")

    target_dir = AUDIO / speaker / "wav"
    target_dir.mkdir(parents=True, exist_ok=True)
    model_wavs, durations, raw_durations = {}, {}, {}
    for stem, path in wavs.items():
        frames = pcm16_mono_frames(path, 44100)
        target = target_dir / path.name
        model_frames = resample_wav(path, target, 44100, frames, force_audio=force_audio)
        durations[stem] = model_frames / SAMPLE_RATE_HZ
        raw_durations[stem] = frames / 44100
        model_wavs[stem] = target
    return SpeakerInventory(speaker, gender, l1, model_wavs, transcripts, alignments, annotations, durations, raw_durations)


def read_phones(path: Path, *, manual: bool) -> ParsedPhones:
    try:
        return parse_phones(path.read_text(encoding="utf-8-sig"), manual=manual)
    except ValueError as error:
        raise ValueError(f"{path.relative_to(ROOT).as_posix()}: {error}") from error


def parse_manual(inventory: SpeakerInventory):
    return inventory.speaker, {
        stem: read_phones(path, manual=True) for stem, path in sorted(inventory.annotations.items())
    }


def collect_issues(issues: list, path: Path, phones: ParsedPhones):
    for issue in phones.issues:
        issues.append({"path": path.relative_to(ROOT).as_posix(), **issue})


def build_rows(inventory: SpeakerInventory, manual: dict[str, ParsedPhones]):
    rows, issues = [], []
    tokens = Counter()
    for stem, wav in inventory.wavs.items():
        annotated = stem in manual
        transcript = inventory.transcripts[stem].read_text(encoding="utf-8-sig").strip()
        if not transcript:
            raise ValueError(f"Empty transcript for {inventory.speaker}/{stem}")
        if annotated:
            phones = manual[stem]
        else:
            path = inventory.alignments[stem]
            phones = read_phones(path, manual=False)
            tokens.update(phones.tokens)
            collect_issues(issues, path, phones)
        rows.append({
            "utt_id": f"l2arctic/{inventory.speaker}/{stem}",
            "source": "l2arctic", "speaker": inventory.speaker, "l1": inventory.l1,
            "gender": inventory.gender, "transcript": transcript,
            "wav_path": wav.relative_to(ROOT).as_posix(), "sample_rate_hz": SAMPLE_RATE_HZ,
            "duration_s": inventory.durations[stem], "annotated": annotated,
            "canonical_phones": phones.canonical,
            "perceived_phones": phones.perceived if annotated else None,
            "perceived_phones_detailed": phones.perceived_detailed if annotated else None,
            "perceived_complete": UNKNOWN_PHONE not in phones.perceived if annotated else None,
            "errors": [
                {
                    **event,
                    "perceived_tokens": [event["perceived"] + ("*" if event["perceived_variant"] else "")]
                    if event["perceived"] is not None else [],
                }
                for event in phones.errors
            ] if annotated else None,
        })
    return rows, tokens, issues


def read_splits(path: Path, speakers: set[str]):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or not isinstance(config.get("name"), str) or not config["name"].strip():
        raise ValueError("Split config needs a name")
    assignment = {}
    for split in ("validation", "test"):
        ids = config.get(split)
        if not isinstance(ids, list) or not ids or any(not isinstance(speaker, str) for speaker in ids):
            raise ValueError(f"The {split} split needs a nonempty list of speaker IDs")
        for speaker in ids:
            if speaker not in speakers or speaker in assignment:
                raise ValueError(f"Unknown or repeated speaker in split config: {speaker}")
            assignment[speaker] = split
    training = speakers - assignment.keys()
    if not training:
        raise ValueError("The split config leaves no training speakers")
    assignment.update(dict.fromkeys(training, "train"))
    return config["name"], assignment


def hindi_holdout_folds(assignment: dict[str, str], hindi: set[str]):
    return {
        held_out: {**assignment, **dict.fromkeys(hindi, "train"), held_out: "test"}
        for held_out in sorted(hindi)
    }


def write_and_check_folds(path: Path, manifest: pd.DataFrame, folds, assignment, hindi):
    fold_rows = [
        {"held_out_hindi": held_out, "speaker": speaker, "split": split}
        for held_out, fold in folds.items()
        for speaker, split in sorted(fold.items())
    ]
    pq.write_table(pa.Table.from_pylist(fold_rows), path)
    stored = pd.read_parquet(path)
    if set(stored["held_out_hindi"]) != hindi:
        raise ValueError("The fold file does not hold out every Hindi speaker")

    utterances = manifest[["speaker", "l1", "annotated"]]
    non_hindi = {speaker: split for speaker, split in assignment.items() if speaker not in hindi}
    for held_out, fold in stored.groupby("held_out_hindi"):
        fold_assignment = dict(zip(fold["speaker"], fold["split"]))
        if len(fold) != len(assignment) or set(fold_assignment) != set(assignment):
            raise ValueError(f"Fold {held_out} is missing speakers or has duplicate assignments")
        if {speaker: fold_assignment[speaker] for speaker in non_hindi} != non_hindi:
            raise ValueError(f"Fold {held_out} changed the non-Hindi assignments")
        joined = utterances.merge(fold[["speaker", "split"]], on="speaker", validate="many_to_one")
        hindi_rows = joined[joined["l1"].eq("Hindi")]
        hindi_test = hindi_rows[hindi_rows["split"].eq("test")]
        hindi_train = hindi_rows[hindi_rows["split"].eq("train")]
        if (len(joined) != len(utterances) or set(hindi_test["speaker"]) != {held_out}
                or set(hindi_train["speaker"]) != hindi - {held_out} or hindi_test["annotated"].sum() != 150):
            raise ValueError(f"Fold {held_out} failed the utterance-level holdout checks")


def write_jsonl(path: Path, records: list[dict]):
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def check_labels(tokens: Counter, issues: list[dict]):
    unmapped = sorted(token for token in tokens if map_phone(token).disposition == "unmapped")
    fatal = sum(issue["fatal"] for issue in issues)
    if unmapped or fatal:
        path = REPORTS / "l2arctic_annotation_issues.jsonl"
        write_jsonl(path, issues)
        raise ValueError(f"{fatal} fatal label issues and {len(unmapped)} unmapped tokens. See {path}.")


def write_phone_map(path: Path, tokens: Counter, variants: Counter):
    entries = []
    for token, count in sorted(tokens.items()):
        phone = map_phone(token)
        entries.append({
            "raw": token, "arpabet": phone.symbol if phone.disposition == "phone" else None,
            "perceived_token": phone.detailed_symbol, "disposition": phone.disposition,
            "variant": phone.variant, "correction": phone.correction, "occurrences": count,
        })
    payload = {
        "model_phones": ARPABET_39, "perceived_unknown_token": UNKNOWN_PHONE,
        "accent_deviations": dict(sorted(variants.items())), "folds": {"AX": "AH"},
        "observed_tokens": entries,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_perceived_labels(manifest: pd.DataFrame, observed: Counter):
    raw_variants = Counter()
    for token, count in observed.items():
        phone = map_phone(token)
        if phone.variant:
            raw_variants[phone.detailed_symbol] += count
    raw_unknowns = sum(count for token, count in observed.items() if map_phone(token).disposition == "indeterminate")

    variants, timed_variants = Counter(), Counter()
    unknowns = timed_unknowns = 0
    columns = ["perceived_phones", "perceived_phones_detailed", "perceived_complete", "errors"]
    allowed = set(ARPABET_39) | {UNKNOWN_PHONE}
    for base, detailed, complete, events in manifest.loc[manifest["annotated"], columns].itertuples(index=False, name=None):
        if len(base) != len(detailed) or not set(base) <= allowed:
            raise ValueError("Perceived sequences have invalid tokens or mismatched positions")
        if complete != (UNKNOWN_PHONE not in base):
            raise ValueError("Perceived completeness disagrees with the unknown token positions")
        for phone, detail in zip(base, detailed):
            if detail != phone:
                if detail != f"{phone}*" or detail not in raw_variants:
                    raise ValueError("A detailed perceived token does not match its base phone")
                variants[detail] += 1
        unknowns += sum(phone == UNKNOWN_PHONE for phone in base)
        timed_variants.update(f"{event['perceived']}*" for event in events if event["perceived_variant"])
        timed_unknowns += sum(event["perceived"] == UNKNOWN_PHONE for event in events)

    if variants != raw_variants or timed_variants != raw_variants or unknowns != raw_unknowns or timed_unknowns != raw_unknowns:
        raise ValueError("Parquet readback changed the source counts for starred variants or unknown phones")
    return variants, unknowns


def error_counts(rows: list[dict]) -> Counter:
    return Counter(event["type"] for row in rows for event in row["errors"] or ())


def quality_summary(rows: list[dict]) -> str:
    counts = error_counts(rows)
    durations = [row["duration_s"] for row in rows]
    return (
        f"{sum(durations) / 3600:.3f} | {len(rows):,} | {sum(row['annotated'] for row in rows):,} | "
        f"{counts['substitution']:,} | {counts['deletion']:,} | {counts['addition']:,}"
    )


def phone_error_pattern(event: dict) -> str:
    canonical = event["canonical"] or "∅"
    perceived = event["perceived"] or ("∅" if event["type"] == "deletion" else "unknown")
    if event["perceived_variant"]:
        perceived += "*"
    return f"{canonical} → {perceived}"


def raw_inventory_report(inventory: list[SpeakerInventory]) -> str:
    def duration_columns(durations):
        return f"{min(durations):.3f} / {median(durations):.3f} / {max(durations):.3f} | {sum(durations) / 60:.2f}"

    lines = [
        "# L2-ARCTIC v5.0 inventory", "",
        "Covers the 24 extracted read-speech speaker folders in `data/raw/l2arctic_release_v5.0`. "
        "Counts include manual TextGrids from `annotation/`. "
        "WAVs, transcripts, and annotations are matched by filename stem within each speaker.", "",
        "| Speaker | L1 | WAVs | Transcripts | Manual annotations | WAVs without transcript | Sample rate (Hz) | "
        "Clip min / median / max (s) | Audio (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    clips = []
    for speaker in inventory:
        lines.append(
            f"| {speaker.speaker} | {speaker.l1} | {len(speaker.wavs):,} | {len(speaker.transcripts):,} | "
            f"{len(speaker.annotations):,} | 0 | 44,100 | {duration_columns(list(speaker.raw_durations.values()))} |"
        )
        clips.extend((duration, f"{speaker.speaker}/{stem}") for stem, duration in speaker.raw_durations.items())

    durations = [duration for duration, _ in clips]
    minimum, shortest = min(clips)
    maximum, longest = max(clips)
    counts = (len(clips), sum(len(speaker.transcripts) for speaker in inventory),
              sum(len(speaker.annotations) for speaker in inventory))
    total_counts = " | ".join(f"**{count:,}**" for count in counts)
    total_duration = " | ".join(f"**{value}**" for value in duration_columns(durations).split(" | "))
    lines.extend([
        f"| **Total** | **{len(inventory)} speakers** | {total_counts} | **0** | **44,100** | {total_duration} |",
        "", "## Sanity checks", "",
        f"- Read all {len(clips):,} WAV headers and checked each last declared frame. Duration is the number of frames "
        "divided by the sample rate. All WAVs are 44,100 Hz mono, 16-bit PCM.",
        f"- The total duration is **{sum(durations) / 3600:.3f} hours**. "
        f"The mean clip duration is **{mean(durations):.3f} s**. The shortest clip is `{shortest}` ({minimum:.3f} s) "
        f"and the longest is `{longest}` ({maximum:.3f} s).",
    ])
    ybaa = next(speaker for speaker in inventory if speaker.speaker == "YBAA")
    if "arctic_a0094" not in ybaa.wavs and all(
        "arctic_a0094" in speaker.annotations for speaker in inventory if speaker != ybaa
    ):
        lines.extend([
            f"- **YBAA has {len(ybaa.annotations)} manual annotations.** The release README lists 149.",
            "  - `arctic_a0094` has a manual annotation for every other speaker. Its matching YBAA WAV is absent.",
            "    The release README records that YBAA did not record this prompt.",
        ])
    lines.extend([
        "- Every WAV has a matching transcript, and every transcript and manual annotation has a matching WAV.",
        "- No WAVs failed the header or last-frame check.",
        "- The WAV and manual annotation counts match the release README for every speaker.",
    ])
    return "\n".join(lines) + "\n"


def quality_report(rows, inventory, split_name, assignment, issues, folds, variants, unknowns):
    durations = [row["duration_s"] for row in rows]
    missing = [speaker.speaker for speaker in inventory if len(speaker.annotations) == 149]
    incomplete = sum(row["perceived_complete"] is False for row in rows)
    counts_by_issue = Counter(issue["issue"] for issue in issues)
    lines = [
        "# L2-ARCTIC v5.0 data quality", "",
        f"Verified **{len(rows):,} WAVs and matched transcripts across {len(inventory)} speakers**. "
        "The 44.1 kHz originals and the 16 kHz mono PCM16 copies passed the last-frame check. "
        "The manifest points to the 16 kHz copies in `data/interim/l2arctic_release_v5.0`. "
        f"Clip duration min / median / max is {min(durations):.3f} / {median(durations):.3f} / {max(durations):.3f} seconds.",
        "",
        f"**{sum(row['annotated'] for row in rows):,} manual annotations and {sum(RELEASE_ERRORS.values()):,} "
        f"tagged errors** match the release README. {', '.join(missing)} has 149 manual annotations. "
        "YBAA did not record `arctic_a0094`, which is manually annotated for the other 23 speakers.", "",
        "The base vocabulary contains 39 ARPAbet phones. `AX` folds into `AH`, stress digits are removed, and pauses, "
        "blank intervals and `spn` are excluded. `perceived_phones` contains base tokens plus `UNK`, and "
        "`perceived_phones_detailed` preserves the same positions and adds the source `*` marker where present. "
        f"Both sequences store the {unknowns:,} source `err` labels as `UNK` across {incomplete:,} utterances. "
        "Error events retain the original labels and timings. For unannotated rows the canonical sequence comes from "
        "the forced alignment, and the perceived sequences and errors are null.",
        "", "## By speaker", "",
        "| Speaker | L1 | Gender | Split | Hours | WAVs | Annotated | Substitutions | Deletions | Additions | "
        "Transcripts | Clip min / median / max (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_speaker = {speaker.speaker: [] for speaker in inventory}
    by_l1 = {speaker.l1: [] for speaker in inventory}
    for row in rows:
        by_speaker[row["speaker"]].append(row)
        by_l1[row["l1"]].append(row)
    for speaker in inventory:
        clip_lengths = list(speaker.durations.values())
        lines.append(
            f"| {speaker.speaker} | {speaker.l1} | {speaker.gender} | {assignment[speaker.speaker]} | "
            f"{quality_summary(by_speaker[speaker.speaker])} | {len(speaker.transcripts):,} | "
            f"{min(clip_lengths):.3f} / {median(clip_lengths):.3f} / {max(clip_lengths):.3f} |"
        )
    lines.extend([
        "", "## By first language", "",
        "| L1 | Hours | WAVs | Annotated | Substitutions | Deletions | Additions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for l1, group in sorted(by_l1.items()):
        lines.append(f"| {l1} | {quality_summary(group)} |")
    lines.append(f"| **Total** | {quality_summary(rows)} |")

    hindi = by_l1["Hindi"]
    others = [row for row in rows if row["l1"] != "Hindi"]
    hindi_patterns, other_patterns = (
        Counter((event["type"], phone_error_pattern(event)) for row in group for event in row["errors"] or ())
        for group in (hindi, others)
    )
    hindi_phones, other_phones = (
        sum(len(row["canonical_phones"]) for row in group if row["annotated"]) for group in (hindi, others)
    )
    lines.extend([
        "", "## Most frequent Hindi-L1 phone errors", "",
        f"Rates are per 1,000 canonical phones in the annotated clips. The denominators are "
        f"{hindi_phones:,} for Hindi-L1 and {other_phones:,} for the pooled other L1 groups. "
        "`*` preserves the annotator's marked pronunciation variant and `∅` indicates an absent phone.",
        "", "| Type | Phone pattern | Hindi count | Hindi rate | Other L1 count | Other L1 rate |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for kind in ERROR_TYPES.values():
        top = sorted(
            ((pattern, count) for (event_type, pattern), count in hindi_patterns.items() if event_type == kind),
            key=lambda item: (-item[1], item[0]),
        )[:5]
        for pattern, count in top:
            other_count = other_patterns[(kind, pattern)]
            lines.append(
                f"| {kind} | {pattern} | {count:,} | {1000 * count / hindi_phones:.2f} | "
                f"{other_count:,} | {1000 * other_count / other_phones:.2f} |"
            )

    lines.extend([
        "", "## Speaker splits", "", f"Split configuration name is `{split_name}`.", "",
        "| Split | Speakers | Hindi-L1 speakers | Utterances | Annotated | Hindi-L1 annotated |",
        "|---|---|---|---:|---:|---:|",
    ])
    for split in ("train", "validation", "test"):
        speakers = sorted(speaker for speaker, part in assignment.items() if part == split)
        group = [row for speaker in speakers for row in by_speaker[speaker]]
        hindi_speakers = [speaker for speaker in speakers if by_speaker[speaker][0]["l1"] == "Hindi"]
        lines.append(
            f"| {split} | {', '.join(speakers)} | {', '.join(hindi_speakers) or 'None'} | {len(group):,} | "
            f"{sum(row['annotated'] for row in group):,} | "
            f"{sum(row['annotated'] and row['l1'] == 'Hindi' for row in group):,} |"
        )
    if split_name == PUBLISHED_SPLIT:
        lines.extend([
            "", "The published Hindi-L1 test subset is TNI alone with 150 annotated utterances. "
            "The release contains 899 annotated dev utterances for these speakers. The paper reports 897 dev utterances "
            "and 900 test utterances. [Paper, §3.1 and Table 1](https://arxiv.org/pdf/2104.08428)",
        ])

    lines.extend([
        "", "## Leave one Hindi speaker out", "",
        "Each fold uses the other three Hindi speakers for training. Non-Hindi assignments follow the selected base split. "
        "The Hindi evaluation subset is the annotated utterances from the held-out speaker. The fold audit verifies "
        "speaker assignment and utterance coverage.", "",
        "| Hindi test speaker | Hindi training speakers | Held-out WAVs | Held-out annotated |",
        "|---|---|---:|---:|",
    ])
    for held_out, fold in folds.items():
        training = [speaker for speaker in folds if fold[speaker] == "train"]
        group = by_speaker[held_out]
        lines.append(f"| {held_out} | {', '.join(training)} | {len(group):,} | {sum(row['annotated'] for row in group):,} |")

    lines.extend([
        "", "## Label audit", "", "There are **zero unmapped phone labels**. "
        f"All **{len(variants)} starred types and {sum(variants.values()):,} occurrences** were verified against both the "
        "detailed perceived sequences and the timed error records. The phone map lists the counts for each starred type.", "",
    ])
    for issue, count in sorted(counts_by_issue.items()):
        lines.append(f"- `{issue}` ({count:,})")
    return "\n".join(lines) + "\n"


def publish(rows, observed, issues, inventory, split_name, assignment):
    with TemporaryDirectory(prefix="l2arctic-", dir=ROOT / "data") as temporary:
        stage = Path(temporary)
        manifest = stage / "l2arctic_manifest.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA), manifest, compression="zstd")
        loaded = pd.read_parquet(manifest)
        if len(loaded) != 26867 or loaded["annotated"].sum() != 3599 or not loaded["utt_id"].is_unique:
            raise ValueError("Parquet readback did not match the expected manifest counts and unique IDs")
        audio_prefix = AUDIO.relative_to(ROOT).as_posix() + "/"
        if not loaded["sample_rate_hz"].eq(SAMPLE_RATE_HZ).all() or not loaded["wav_path"].str.startswith(audio_prefix).all():
            raise ValueError("The manifest must reference the 16 kHz audio copies")
        if loaded.groupby("speaker")["split"].nunique().to_dict() != dict.fromkeys(assignment, 1):
            raise ValueError("Parquet readback contains an incomplete or overlapping speaker split")
        if loaded.groupby("speaker")["split"].first().to_dict() != assignment:
            raise ValueError("Parquet split assignments differ from the selected configuration")

        variants, unknowns = check_perceived_labels(loaded, observed)
        hindi = {speaker.speaker for speaker in inventory if speaker.l1 == "Hindi"}
        folds = hindi_holdout_folds(assignment, hindi)
        fold_file = stage / "l2arctic_hindi_loho_splits.parquet"
        write_and_check_folds(fold_file, loaded, folds, assignment, hindi)

        phone_map = stage / "l2arctic_phone_map.json"
        log = stage / "l2arctic_annotation_issues.jsonl"
        report = stage / "l2arctic_quality.md"
        inventory_report = stage / "l2arctic_inventory.md"
        write_phone_map(phone_map, observed, variants)
        write_jsonl(log, issues)
        inventory_report.write_text(raw_inventory_report(inventory), encoding="utf-8")
        report.write_text(
            quality_report(rows, inventory, split_name, assignment, issues, folds, variants, unknowns), encoding="utf-8"
        )
        for path, destination in (
            (manifest, PROCESSED), (fold_file, PROCESSED), (phone_map, PROCESSED), (log, REPORTS), (report, REPORTS),
            (inventory_report, REPORTS),
        ):
            publish_file(path, destination)
        print(f"Verified {len(folds)} Hindi holdout folds, {unknowns:,} UNK tokens, and {len(variants)} starred types")


def build(*, splits: Path = DEFAULT_SPLITS, force_audio: bool = False):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    metadata = sorted(RELEASE_ROWS.findall((RAW / "README.md").read_text(encoding="utf-8-sig")))
    speaker_ids = {speaker for speaker, *_ in metadata}
    actual_speakers = {p.name for p in RAW.iterdir() if p.is_dir() and re.fullmatch(r"[A-Z]+", p.name)}
    if len(metadata) != 24 or len(speaker_ids) != 24 or actual_speakers != speaker_ids:
        raise ValueError("The extracted read-speech folders do not match the release's 24 speakers")
    split_name, assignment = read_splits(splits, speaker_ids)

    observed, issues = Counter(), []
    with ThreadPoolExecutor(max_workers=8) as workers:
        print("Checking the original WAVs and preparing 16 kHz mono copies", flush=True)
        inventory = list(workers.map(partial(inventory_speaker, force_audio=force_audio), metadata))
        print("Parsing the manual phones tiers", flush=True)
        manual = dict(workers.map(parse_manual, inventory))
        totals = Counter()
        for speaker in inventory:
            for stem, phones in manual[speaker.speaker].items():
                observed.update(phones.tokens)
                collect_issues(issues, speaker.annotations[stem], phones)
                totals.update(event["type"] for event in phones.errors)
        check_labels(observed, issues)
        if totals != RELEASE_ERRORS:
            raise ValueError(f"Manual error totals {dict(totals)} differ from the release README {RELEASE_ERRORS}")

        print(f"Matched README error totals {dict(totals)}. Building manifest rows", flush=True)
        rows = []
        batches = workers.map(build_rows, inventory, (manual[speaker.speaker] for speaker in inventory))
        for batch, tokens, batch_issues in batches:
            rows.extend(batch)
            observed.update(tokens)
            issues.extend(batch_issues)

    check_labels(observed, issues)
    for row in rows:
        row["split"] = assignment[row["speaker"]]
    print(f"Validating Parquet with pandas and publishing reports for {split_name}", flush=True)
    publish(rows, observed, issues, inventory, split_name, assignment)
    print(f"Verified {len(rows):,} rows, {len(assignment)} speakers, and zero unmapped phones")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS, help="JSON with name, validation and test speaker IDs")
    args = parser.parse_args()
    build(splits=args.splits)


if __name__ == "__main__":
    main()
