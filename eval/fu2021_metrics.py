"""Three-alignment detection counts used by the released Fu et al. evaluator."""

from collections import Counter
from pathlib import Path

from eval.phoneme_scoring import align_canonical


def read_phone_sequences(path: Path) -> dict[str, list[str]]:
    sequences = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utterance, *phones = line.split()
        if utterance in sequences:
            raise ValueError(f"Repeated utterance {utterance} in {path}")
        sequences[utterance] = phones
    return sequences


def paper_counts(canonical: list[str], human: list[str], predicted: list[str]) -> Counter:
    # The released scorer projects through the human alignment for correct phones,
    # substitutions, and insertions. Gold deletions use the canonical alignment.
    human_alignment = align_canonical(human, predicted)
    human_predictions = [step["perceived"] for step in human_alignment if step["type"] != "addition"]
    canonical_predictions = [
        step["perceived"] for step in align_canonical(canonical, predicted) if step["type"] != "addition"
    ]
    counts = Counter(per_edits=sum(step["type"] != "correct" for step in human_alignment), per_phones=len(human))
    human_position = 0
    for gold in align_canonical(canonical, human):
        expected, heard = gold["canonical"], gold["perceived"]
        kind = gold["type"]
        counts[kind] += 1
        if heard is None:
            hypothesis = canonical_predictions[gold["position"]]
        else:
            hypothesis = human_predictions[human_position]
            human_position += 1

        if kind == "correct":
            counts["ta" if hypothesis == heard else "fp"] += 1
        elif hypothesis == expected:
            counts["fn"] += 1
        else:
            counts["tp"] += 1
            counts["correct_diagnosis" if hypothesis == heard else "diagnosis_error"] += 1
    return counts
