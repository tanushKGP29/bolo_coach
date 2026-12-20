"""Check that the CTC model can memorize a fixed sample of gold training clips."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
from threading import Event, Thread

import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup

from data_tools.manifest import ROOT, SAMPLE_RATE_HZ, atomic_destination
from eval.phoneme_scoring import masked_per_counts
from eval.pretrained_phonemes import ctc_tokens, frame_length
from training.ctc_setup import BLANK_ID, CTC_LABELS
from training.run_provenance import record_run, write_json
from training.train_ctc import (collect_training_rows, ctc_batch, length_batches, load_training_model,
                                make_optimizer, read_config, seed_training, train_epoch)


def device_used_mib():
    result = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10, check=True)
    return int(result.stdout.strip())


def monitor_device(stop, readings, seconds):
    while not stop.is_set():
        try:
            readings.append(device_used_mib())
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(seconds)


def fit_metrics(model, extractor, rows, batches):
    model.eval()
    labels = dict(enumerate(CTC_LABELS))
    loss_sum = edits = phones = exact = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch in batches:
            examples = [rows[index] for index in batch]
            inputs, lengths = ctc_batch(examples, extractor)
            output = model(**inputs)
            loss_sum += output.loss.item() * len(batch)
            for row, length, ids in zip(examples, lengths, output.logits.argmax(dim=-1).cpu().tolist(), strict=True):
                predicted = ctc_tokens(ids[:frame_length(length, model.config)], labels, BLANK_ID)
                distance, count = masked_per_counts(list(row.target_phones), predicted)
                edits += distance
                phones += count
                exact += distance == 0
    return {"ctc_loss": loss_sum / len(rows), "per": edits / phones, "exact_clips": exact}


def write_result(run, results, lengths, debug):
    final = results["epochs"][-1]
    memory = results["memory"]
    lines = [
        "# RTX 4060 CTC memorization check", "",
        f"Result **{'PASS' if results['passed'] else 'FAIL'}**. The target mean CTC loss was {debug['target_mean_ctc_loss']:.3f}.", "",
        f"The seed-{debug['seed']} sample contains {len(lengths)} gold training clips totaling "
        f"{sum(lengths) / SAMPLE_RATE_HZ:.1f} seconds. The longest clip is {max(lengths) / SAMPLE_RATE_HZ:.2f} seconds.",
        "The run used FP16 autocast, a frozen convolutional front-end, and activation checkpointing. "
        "Masking and dropout were disabled for memorization. All metrics below are on the same training clips.", "",
        "| Fit measure | Initial | Final |", "|---|---:|---:|",
        f"| Mean CTC loss | {results['initial']['ctc_loss']:.5f} | {final['ctc_loss']:.5f} |",
        f"| Greedy training PER | {results['initial']['per']:.2%} | {final['per']:.2%} |",
        f"| Exact phone sequences | {results['initial']['exact_clips']}/{len(lengths)} | {final['exact_clips']}/{len(lengths)} |",
        "", f"Completed {final['epoch']} epochs and {sum(item['updates'] for item in results['epochs'])} optimizer updates.",
        "", "| GPU memory measure | Peak |", "|---|---:|",
        f"| PyTorch allocated tensors | {memory['allocated_mib']:.1f} MiB |",
        f"| PyTorch allocator reservation | {memory['reserved_mib']:.1f} MiB |",
    ]
    if memory["device_mib"] is not None:
        lines.append(f"| Whole device, sampled every {debug['memory_sample_seconds']:g} s with `nvidia-smi` | {memory['device_mib']} MiB |")
    lines.extend(["", f"Run records are in `{run.relative_to(ROOT).as_posix()}`."])
    report = ROOT / "data/reports/rtx4060_ctc_memorization.md"
    with atomic_destination(report) as pending:
        pending.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("ctc_debug.json"))
    debug = json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig"))
    config = read_config(ROOT / debug["training_config"])
    config.update(seed=debug["seed"], epochs=debug["max_epochs"], gradient_accumulation=debug["gradient_accumulation"],
                  evaluation={"split": "training_sample", "benchmark": False}, debug=debug)
    config["optimizer"].update({key: debug[key] for key in ("encoder_lr", "head_lr", "weight_decay")})
    config["schedule"]["warmup_fraction"] = debug["warmup_fraction"]
    config["model"].update({key: 0.0 for key in config["model"] if key.endswith("dropout") or key == "layerdrop"})
    config["model"]["apply_spec_augment"] = False
    seed_training(config)
    checkpoint = ROOT / config["initial_checkpoint"]
    targets = ROOT / config["training_targets"]
    model, extractor = load_training_model(checkpoint, config)
    rows, lengths = collect_training_rows(targets, model.config, sample_count=debug["clips"], seed=debug["seed"])
    batches = length_batches(lengths, config["max_clips_per_batch"], config["max_padded_samples"])
    steps = math.ceil(len(batches) / config["gradient_accumulation"]) * config["epochs"]
    run = ROOT / config["run_root"] / datetime.now(timezone.utc).strftime("ctc-memorization-%Y%m%dT%H%M%S-%fZ")
    run.mkdir(parents=True)
    record_run(run, config, checkpoint, targets, rows, pd.DataFrame(columns=["wav_path"]), model)
    write_json(run / "sample.json", [row.utt_id for row in rows])
    print(f"Run directory: {run}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    stop, readings = Event(), []
    poll = Thread(target=monitor_device, args=(stop, readings, debug["memory_sample_seconds"]), daemon=True)
    poll.start()
    try:
        model.to("cuda")
        optimizer = make_optimizer(model, config)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * debug["warmup_fraction"]), steps)
        scaler = torch.amp.GradScaler("cuda", init_scale=config["initial_loss_scale"])
        results = {"initial": fit_metrics(model, extractor, rows, batches), "epochs": [], "passed": False}
        print(f"Initial fit loss {results['initial']['ctc_loss']:.4f}", flush=True)
        for epoch in range(1, config["epochs"] + 1):
            order = batches.copy()
            random.Random(config["seed"] + epoch).shuffle(order)
            trained = train_epoch(model, extractor, optimizer, scheduler, scaler, rows, order, config)
            fit = fit_metrics(model, extractor, rows, batches)
            results["epochs"].append({"epoch": epoch, **trained, **fit})
            results["memory"] = {
                "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "device_mib": max(readings, default=None),
            }
            results["passed"] = fit["ctc_loss"] <= debug["target_mean_ctc_loss"]
            write_json(run / "fit.json", results)
            print(f"Epoch {epoch:02d}: loss {fit['ctc_loss']:.5f}, PER {fit['per']:.2%}, "
                  f"exact {fit['exact_clips']}/{len(rows)}, peak allocation {results['memory']['allocated_mib']:.0f} MiB", flush=True)
            if results["passed"]:
                break
        write_result(run, results, lengths, debug)
        if not results["passed"]:
            raise RuntimeError("The fixed training sample did not reach the memorization loss target")
    finally:
        stop.set()
        poll.join()


if __name__ == "__main__":
    main()
