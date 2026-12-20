"""Shared audio paths, Parquet types, and atomic publishing for dataset builds."""

from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import pyarrow as pa


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE_HZ = 16000

ERROR_SCHEMA = pa.struct([
    ("type", pa.string()), ("start_s", pa.float64()), ("end_s", pa.float64()),
    ("canonical", pa.string()), ("perceived", pa.string()), ("perceived_variant", pa.bool_()),
    ("raw_label", pa.string()), ("canonical_index", pa.int32()),
    ("perceived_tokens", pa.list_(pa.string())),
])
WORD_SCORE_SCHEMA = pa.struct([
    ("text", pa.string()), ("accuracy", pa.float64()), ("stress", pa.float64()), ("total", pa.float64()),
    ("phone_start", pa.int32()), ("phone_accuracy", pa.list_(pa.float64())),
])
SCORE_SCHEMA = pa.struct([
    ("accuracy", pa.float64()), ("completeness", pa.float64()), ("fluency", pa.float64()),
    ("prosodic", pa.float64()), ("total", pa.float64()), ("words", pa.list_(WORD_SCORE_SCHEMA)),
])
MANIFEST_SCHEMA = pa.schema([
    ("utt_id", pa.string()), ("source", pa.string()), ("speaker", pa.string()),
    ("l1", pa.string()), ("gender", pa.string()), ("transcript", pa.string()),
    ("wav_path", pa.string()), ("sample_rate_hz", pa.int32()), ("duration_s", pa.float64()),
    ("annotated", pa.bool_()), ("canonical_phones", pa.list_(pa.string())),
    ("perceived_phones", pa.list_(pa.string())), ("perceived_phones_detailed", pa.list_(pa.string())),
    ("perceived_complete", pa.bool_()), ("errors", pa.list_(ERROR_SCHEMA)), ("split", pa.string()),
    ("scores", SCORE_SCHEMA),
])


@contextmanager
def atomic_destination(path: Path):
    # Temporary siblings inherit the destination folder's Windows access permissions.
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        pending = Path(target.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def publish_file(source: Path, destination: Path):
    with atomic_destination(destination / source.name) as pending:
        shutil.copyfile(source, pending)
