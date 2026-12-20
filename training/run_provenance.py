"""Record the source, environment and train/dev input versions for a CTC run."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import platform
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import transformers

from data_tools.manifest import ROOT, atomic_destination
from eval.dual_scoring import RAW
from eval.evaluate_ctc import checkpoint_digest
from eval.pretrained_phonemes import BATCH_SIZE, MAX_PADDED_SAMPLES


def write_json(path, value):
    with atomic_destination(path) as pending:
        pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def git_output(*args):
    return subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-c", "core.excludesFile=.gitignore", *args],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


def record_run(run, config, checkpoint, targets, train_rows, dev, model):
    write_json(run / "config.json", config)
    write_json(run / "model_config.json", model.config.to_dict())
    sources = sorted({
        path for folder in ("training", "data_tools", "eval")
        for pattern in ("*.py", "*.json") for path in (ROOT / folder).glob(pattern)
    })
    source_hash = hashlib.sha256()
    with atomic_destination(run / "source.zip") as pending, ZipFile(pending, "w", ZIP_DEFLATED) as archive:
        for path in sources:
            name = path.relative_to(ROOT).as_posix()
            contents = path.read_bytes()
            source_hash.update(name.encode() + b"\0" + hashlib.sha256(contents).digest())
            archive.writestr(name, contents)

    commit = git_output("rev-parse", "--verify", "HEAD")
    status = git_output("status", "--porcelain", "--untracked-files=all")
    dev_references = []
    for row in dev.itertuples(index=False):
        _, speaker, stem = row.utt_id.split("/")
        dev_references.append(RAW / speaker / "annotation" / f"{stem}.TextGrid")
    files = sorted({ROOT / row.wav_path for row in train_rows} | {ROOT / path for path in dev["wav_path"]} | set(dev_references))
    with ThreadPoolExecutor(max_workers=config["cpu_threads"]) as pool:
        inputs = {path.relative_to(ROOT).as_posix(): digest for path, digest in zip(files, pool.map(file_digest, files), strict=True)}
    data = {
        "release": "L2-ARCTIC v5.0", "train_clips": len(train_rows), "dev_clips": len(dev),
        "training_targets_sha256": file_digest(targets), "train_dev_file_sha256": inputs,
    }
    version = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    write_json(run / "data_version.json", {**data, "sha256": version})
    write_json(run / "run.json", {
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "git_status": status.stdout.splitlines() if status.returncode == 0 else None,
        "source_sha256": source_hash.hexdigest(), "data_version_sha256": version,
        "initial_checkpoint_sha256": checkpoint_digest(checkpoint),
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dev_decoder": {"precision": "fp16", "max_clips": BATCH_SIZE, "max_padded_samples": MAX_PADDED_SAMPLES},
    })
