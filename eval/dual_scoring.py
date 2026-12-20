"""The two scoring methods fixed for L2-ARCTIC evaluation."""

from collections import Counter

from data_tools.l2arctic_annotations import ARPABET_39, UNKNOWN_PHONE, parse_phones
from data_tools.manifest import ROOT, atomic_destination
from eval.fu2021_metrics import paper_counts
from eval.phoneme_scoring import OUT_OF_VOCABULARY, align_canonical, detection_counts, masked_per_counts
from eval.protocol import VERSION


RAW = ROOT / "data/raw/l2arctic_release_v5.0"
ALLOWED = set(ARPABET_39) | {OUT_OF_VOCABULARY}


def score(frame, predictions):
    if predictions.keys() != set(frame["utt_id"]):
        raise ValueError("Predictions must cover the entire selected split")
    totals = {name: (0, Counter(), Counter()) for name in ("Overall", "Hindi-L1")}
    for row in frame.itertuples(index=False):
        recognized = predictions[row.utt_id]
        if set(recognized) - ALLOWED:
            raise ValueError(f"Unexpected hypothesis token for {row.utt_id}")
        _, speaker, stem = row.utt_id.split("/")
        annotation = RAW / speaker / "annotation" / f"{stem}.TextGrid"
        human = parse_phones(annotation.read_text(encoding="utf-8-sig"))
        if human.canonical != list(row.canonical_phones) or human.perceived != list(row.perceived_phones):
            raise ValueError(f"Manual reference disagrees with the frozen manifest for {row.utt_id}")
        gold = [{**event, "position": pos} for event, pos in zip(human.errors, human.error_positions, strict=True)]
        aligned = align_canonical(human.canonical, recognized)
        tp, fp, fn = detection_counts(gold, aligned)
        per_edits, per_phones = masked_per_counts(human.perceived, recognized)
        local = dict(tp=tp, fp=fp, fn=fn, per_edits=per_edits, per_phones=per_phones)
        perceived = ["err" if phone == UNKNOWN_PHONE else phone for phone in human.perceived]
        fu = paper_counts(human.canonical, perceived, recognized)
        groups = ("Overall", "Hindi-L1") if row.l1 == "Hindi" else ("Overall",)
        for group in groups:
            clips, local_total, fu_total = totals[group]
            local_total.update(local)
            fu_total.update(fu)
            totals[group] = (clips + 1, local_total, fu_total)

    return [
        summarize(group, clips, method, values)
        for group, (clips, local, fu) in totals.items()
        for method, values in (("TextGrid", local), ("Fu et al.", fu))
    ]


def summarize(group, clips, method, counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return dict(
        group=group, clips=clips, method=method, tp=tp, fp=fp, fn=fn,
        precision=tp / (tp + fp) if tp + fp else 0,
        recall=tp / (tp + fn) if tp + fn else 0,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0,
        per=counts["per_edits"] / counts["per_phones"],
    )


def write_report(path, title, split, metrics):
    hindi = "SVBI" if split == "validation" else "TNI"
    lines = [
        f"# {title}", "",
        f"Protocol `{VERSION}` using the {'dev' if split == 'validation' else 'final test'} split. Hindi-L1 speaker is {hindi}.", "",
        "| Group | Clips | Scorer | TP | FP | FN | Precision | Recall | F1 | PER |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            "| {group} | {clips} | {method} | {tp:,} | {fp:,} | {fn:,} | {precision:.2%} | "
            "{recall:.2%} | {f1:.2%} | {per:.2%} |".format(**row)
        )
    lines.extend([
        "", "TextGrid PER masks human `UNK`. Fu et al. PER treats `err` as a literal phone label. "
        "Both detection scores can credit an error independently of the diagnosed phone identity.",
    ])
    with atomic_destination(path) as pending:
        pending.write_text("\n".join(lines) + "\n", encoding="utf-8")
