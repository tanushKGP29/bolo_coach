"""Score the saved pretrained predictions on the dev split under both methods."""

import pandas as pd
import pyarrow.parquet as pq

from data_tools.manifest import ROOT
from eval.dual_scoring import score, write_report
from eval.phoneme_scoring import ipa_to_arpabet
from eval.pretrained_phonemes import DEV_PREDICTIONS, MODEL_ID, PREDICTIONS, REVISION
from eval.protocol import dev_rows


def main():
    rows = dev_rows()
    source = DEV_PREDICTIONS if DEV_PREDICTIONS.is_file() else PREDICTIONS
    metadata = pq.read_schema(source).metadata
    if metadata.get(b"revision") != REVISION.encode() or metadata.get(b"model_id") != MODEL_ID.encode():
        raise ValueError("Predictions do not come from the pinned pretrained checkpoint")
    raw = pd.read_parquet(source, filters=[("utt_id", "in", rows["utt_id"].to_list())])
    if not raw["utt_id"].is_unique:
        raise ValueError("The prediction file contains duplicate dev clips")
    predictions = {
        row.utt_id: [phone for token in row.ipa_tokens for phone in ipa_to_arpabet(token)]
        for row in raw.itertuples(index=False)
    }
    report = ROOT / "data/reports/l2arctic_pretrained_dev.md"
    write_report(report, "Pretrained phoneme baseline on dev", "validation", score(rows, predictions))
    print(f"Scored {len(rows):,} dev clips with both methods. Report: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
