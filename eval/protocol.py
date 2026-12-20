"""Frozen L2-ARCTIC evaluation splits and final-test gate."""

import json

import pandas as pd

from data_tools.manifest import ROOT, atomic_destination


VERSION = "l2arctic-v1"
# Frozen zero-shot dev TextGrid counts (TP, FP, FN).
DEV_BASELINE_TEXTGRID_F1 = 2 * 1356 / (2 * 1356 + 2658 + 3042)
MANIFEST = ROOT / "data/processed/l2arctic_manifest.parquet"
DEV_DIR = ROOT / "data/eval/dev"
FINAL_LOCK = ROOT / "data/eval/l2arctic_final_test.json"
DEV_SPEAKERS = set("MBMPS NCC SVBI THV YBAA YDCK".split())
TEST_SPEAKERS = set("NJS TLV TNI TXHC YKWK ZHAA".split())
TRAIN_SPEAKERS = set("ABA ASI BWC EBVS ERMS HJK HKK HQTV LXC PNV RRBI SKA".split())


def _rows(split, speakers, count, hindi):
    rows = pd.read_parquet(MANIFEST, filters=[("split", "=", split), ("annotated", "=", True)])
    if len(rows) != count or set(rows["speaker"]) != speakers or not rows["utt_id"].is_unique:
        raise ValueError(f"The annotated {split} partition disagrees with the frozen protocol")
    hindi_rows = rows.loc[rows["l1"].eq("Hindi")]
    if hindi_rows["speaker"].value_counts().to_dict() != {hindi: 150}:
        raise ValueError(f"The {split} Hindi-L1 subset disagrees with the frozen protocol")
    return rows.sort_values(["duration_s", "utt_id"], ascending=[False, True])


def dev_rows():
    return _rows("validation", DEV_SPEAKERS, 899, "SVBI")


def open_final_test(checkpoint_digest):
    receipt = DEV_DIR / f"{checkpoint_digest}.json"
    if not receipt.is_file():
        raise ValueError("Run and record dev scoring for this exact checkpoint before final test")
    dev = json.loads(receipt.read_text(encoding="utf-8"))
    if (dev["protocol"], dev["checkpoint"], dev["split"]) != (VERSION, checkpoint_digest, "validation"):
        raise ValueError("The dev receipt does not match this checkpoint and protocol")
    reservation = {"protocol": VERSION, "checkpoint": checkpoint_digest, "state": "started"}
    FINAL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FINAL_LOCK.open("x", encoding="utf-8") as file:
            json.dump(reservation, file, indent=2)
    except FileExistsError as error:
        raise RuntimeError(f"The final test has already been reserved. See {FINAL_LOCK}.") from error
    return _rows("test", TEST_SPEAKERS, 900, "TNI")


def record_final_result(checkpoint_digest, report):
    result = json.loads(FINAL_LOCK.read_text(encoding="utf-8"))
    if result != {"protocol": VERSION, "checkpoint": checkpoint_digest, "state": "started"}:
        raise RuntimeError("The final-test reservation does not match this run")
    result.update(state="complete", report=report.relative_to(ROOT).as_posix())
    with atomic_destination(FINAL_LOCK) as pending:
        pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
