"""Fixed IPA mapping and edit-distance scoring for the pretrained baseline."""

from collections import Counter
import unicodedata

from data_tools.l2arctic_annotations import UNKNOWN_PHONE


OUT_OF_VOCABULARY = "OOV"
NON_SEGMENTS = {"<pad>", "<s>", "</s>", "", "ʲ"}
BASE_PHONES = {
    "AA": "ɑ ɒ a ä", "AE": "æ", "AH": "ʌ ə ɐ", "AO": "ɔ", "AW": "aʊ au ɑu æʊ",
    "AY": "aɪ ai", "B": "b bʰ", "CH": "tʃ t͡ʃ tS tɕ tʃʰ", "D": "d dʰ d̪ ɖ", "DH": "ð",
    "EH": "ɛ e̞", "ER": "ɝ ɚ ɜ", "EY": "eɪ ei ɛɪ e", "F": "f", "G": "ɡ g ɡʰ",
    "HH": "h ɦ", "IH": "ɪ ᵻ ɨ", "IY": "i", "JH": "dʒ d͡ʒ dZ dʑ", "K": "k kʰ kh",
    "L": "l ɫ l̩", "M": "m m̩", "N": "n n̩ ɳ", "NG": "ŋ", "OW": "oʊ əʊ ou o",
    "OY": "ɔɪ oɪ", "P": "p pʰ ph", "R": "ɹ r ɻ ɽ r̩", "S": "s s̪ s.", "SH": "ʃ S ʂ ɕ",
    "T": "t tʰ t̪ ʈ ɾ th", "TH": "θ", "UH": "ʊ", "UW": "u ʉ", "V": "v ʋ", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ ʐ ʑ",
}
IPA_MAP = {ipa: (phone,) for phone, spellings in BASE_PHONES.items() for ipa in spellings.split()}
IPA_MAP.update({
    "ɑɹ": ("AA", "R"), "ɔɹ": ("AO", "R"), "oɹ": ("OW", "R"), "ɛɹ": ("EH", "R"),
    "ɪɹ": ("IH", "R"), "ʊɹ": ("UH", "R"), "əl": ("AH", "L"), "iə": ("IY", "AH"),
    "ɪə": ("IH", "AH"), "ʊə": ("UH", "AH"), "eə": ("EH", "AH"), "aɪɚ": ("AY", "ER"),
    "aɪə": ("AY", "AH"), "ju": ("Y", "UW"), "ts": ("T", "S"), "ts.": ("T", "S"),
    "dz": ("D", "Z"), "pf": ("P", "F"),
})


def ipa_to_arpabet(token: str) -> tuple[str, ...]:
    key = unicodedata.normalize("NFC", token.strip()).strip("ˈˌ").replace("ː", "").replace(":", "")
    if key in NON_SEGMENTS:
        return ()
    return IPA_MAP.get(key, (OUT_OF_VOCABULARY,))


def align_canonical(canonical: list[str], predicted: list[str]) -> list[dict]:
    """Trace a unit-cost global alignment, preferring diagonal, deletion, then addition on ties."""
    width = len(predicted) + 1
    distances = [list(range(width))] + [[i] + [0] * (width - 1) for i in range(1, len(canonical) + 1)]
    for i, expected in enumerate(canonical, start=1):
        for j, heard in enumerate(predicted, start=1):
            distances[i][j] = min(
                distances[i - 1][j - 1] + (expected != heard),
                distances[i - 1][j] + 1,
                distances[i][j - 1] + 1,
            )

    i, j = len(canonical), len(predicted)
    operations = []
    while i or j:
        expected = canonical[i - 1] if i else None
        heard = predicted[j - 1] if j else None
        here = distances[i][j]
        if i and j and here == distances[i - 1][j - 1] + (expected != heard):
            operations.append({"type": "correct" if expected == heard else "substitution",
                               "position": i - 1, "canonical": expected, "perceived": heard})
            i, j = i - 1, j - 1
        elif i and here == distances[i - 1][j] + 1:
            operations.append({"type": "deletion", "position": i - 1, "canonical": expected, "perceived": None})
            i -= 1
        else:
            operations.append({"type": "addition", "position": i, "canonical": None, "perceived": heard})
            j -= 1
    return operations[::-1]


def detection_counts(gold: list[dict], predicted: list[dict]):
    expected = Counter((event["position"], event["type"] == "addition") for event in gold)
    flagged = Counter((event["position"], event["type"] == "addition") for event in predicted if event["type"] != "correct")
    return sum((expected & flagged).values()), sum((flagged - expected).values()), sum((expected - flagged).values())


def masked_per_counts(perceived: list[str], predicted: list[str]) -> tuple[int, int]:
    """Ignore a reference UNK's identity and give it at most one hypothesis token."""
    row = list(range(len(predicted) + 1))
    known = 0
    for reference in perceived:
        unknown = reference == UNKNOWN_PHONE
        known += not unknown
        deletion_cost = 0 if unknown else 1
        next_row = [row[0] + deletion_cost]
        for j, hypothesis in enumerate(predicted, start=1):
            substitution_cost = 0 if unknown or reference == hypothesis else 1
            next_row.append(min(row[j - 1] + substitution_cost, row[j] + deletion_cost, next_row[j - 1] + 1))
        row = next_row
    return row[-1], known
