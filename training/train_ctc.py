"""Fine-tune the initialized ARPAbet CTC checkpoint using train and dev only."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, get_linear_schedule_with_warmup

from data_tools.manifest import ROOT, SAMPLE_RATE_HZ, publish_file
from data_tools.prepare_audio import pcm16_mono_frames
from eval.dual_scoring import score, write_report
from eval.pretrained_phonemes import frame_length, greedy_decode, load_audio
from eval.protocol import DEV_BASELINE_TEXTGRID_F1, TRAIN_SPEAKERS, VERSION, dev_rows
from training.ctc_setup import BLANK_ID, CTC_LABELS, PHONE_IDS
from training.run_provenance import record_run, write_json


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if config["evaluation"] != {
        "protocol": VERSION, "split": "validation", "every_epochs": 1,
        "checkpoint_metrics": ["overall_textgrid_f1", "overall_textgrid_masked_per"],
        "gate_metric": "overall_textgrid_f1",
    }:
        raise ValueError("Training requires frozen dev scoring every epoch, F1 and PER checkpoints, and an F1 gate")
    for name in ("cpu_threads", "epochs", "max_clips_per_batch", "max_padded_samples", "gradient_accumulation"):
        if not isinstance(config[name], int) or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    limit = config["max_train_batches_per_epoch"]
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("max_train_batches_per_epoch must be null or a positive integer")
    if config["precision"] != "fp16" or config["freeze_feature_encoder"] is not True:
        raise ValueError("This recipe uses FP16 autocast and a frozen audio front-end")
    if config["use_hub_kernels"] is not False:
        raise ValueError("The local training recipe uses the installed PyTorch kernels")
    optimizer = config["optimizer"]
    if optimizer["name"] != "adamw" or not 0 < optimizer["encoder_lr"] < optimizer["head_lr"]:
        raise ValueError("AdamW requires a positive encoder rate and a larger head rate")
    if config["schedule"]["name"] != "linear" or not 0 <= config["schedule"]["warmup_fraction"] < 1:
        raise ValueError("Expected a linear schedule and a warmup fraction in [0, 1)")
    settings = config["model"]
    if settings["ctc_loss_reduction"] != "mean" or not settings["apply_spec_augment"] or not 0 < settings["mask_time_prob"] < 1:
        raise ValueError("Training requires mean CTC loss and enabled time masking")
    return config


def collect_training_rows(targets, model_config, *, sample_count=None, seed=None):
    frame = pd.read_parquet(targets)
    if len(frame) != 1679 or set(frame["speaker"]) != TRAIN_SPEAKERS or not frame["utt_id"].is_unique:
        raise ValueError("Expected the frozen 1,679 eligible training clips")
    rows = list(frame.itertuples(index=False))
    if sample_count is not None:
        rows = random.Random(seed).sample(rows, sample_count)
    lengths = []
    for row in rows:
        expected_prefix = f"data/interim/l2arctic_release_v5.0/{row.speaker}/wav/"
        if not row.utt_id.startswith(f"l2arctic/{row.speaker}/") or not row.wav_path.startswith(expected_prefix):
            raise ValueError(f"Training path disagrees with the declared speaker for {row.utt_id}")
        labels = list(row.labels)
        expected = [PHONE_IDS.get(phone, BLANK_ID) for phone in row.target_phones]
        if not labels or BLANK_ID in expected or labels != expected:
            raise ValueError(f"Invalid CTC targets for {row.utt_id}")
        frames = pcm16_mono_frames(ROOT / row.wav_path, SAMPLE_RATE_HZ)
        available = frame_length(frames, model_config)
        minimum = len(labels) + sum(left == right for left, right in zip(labels, labels[1:]))
        if available < minimum or available < model_config.mask_time_length:
            raise ValueError(f"Audio too short for CTC targets or time masking in {row.utt_id}")
        lengths.append(frames)
    return rows, lengths


def length_batches(lengths, max_clips, max_padded_samples):
    batches, batch = [], []
    for index in sorted(range(len(lengths)), key=lengths.__getitem__):
        if batch and (len(batch) == max_clips or lengths[index] * (len(batch) + 1) > max_padded_samples):
            batches.append(batch)
            batch = []
        batch.append(index)
    if batch:
        batches.append(batch)
    return batches


def ctc_batch(examples, extractor):
    audio = [load_audio(row) for row in examples]
    inputs = extractor(audio, sampling_rate=SAMPLE_RATE_HZ, padding=True,
                       return_attention_mask=True, return_tensors="pt")
    targets = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row.labels, dtype=torch.long) for row in examples], batch_first=True, padding_value=-100,
    )
    return {
        "input_values": inputs.input_values.to("cuda"), "attention_mask": inputs.attention_mask.to("cuda"),
        "labels": targets.to("cuda"),
    }, [len(clip) for clip in audio]


def train_epoch(model, extractor, optimizer, scheduler, scaler, rows, batches, config):
    model.train()
    loss_sum = clips = updates = skipped = 0
    accumulation = config["gradient_accumulation"]
    for start in range(0, len(batches), accumulation):
        group = batches[start:start + accumulation]
        group_clips = sum(map(len, group))
        optimizer.zero_grad(set_to_none=True)
        for batch in group:
            examples = [rows[index] for index in batch]
            inputs, _ = ctc_batch(examples, extractor)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(**inputs).loss
            if not torch.isfinite(loss.detach()).item():
                raise RuntimeError(f"Nonfinite CTC loss for {examples[0].utt_id}")
            scaler.scale(loss * (len(batch) / group_clips)).backward()
            loss_sum += loss.detach().item() * len(batch)
            clips += len(batch)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["optimizer"]["max_grad_norm"])
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            skipped += 1
        else:
            scheduler.step()
            updates += 1
    optimizer.zero_grad(set_to_none=True)
    if not updates:
        raise RuntimeError("All optimizer updates were skipped by FP16 gradient scaling")
    return {"train_loss": loss_sum / clips, "train_clips": clips, "updates": updates, "skipped_updates": skipped}


def move_adam_moments(optimizer, device):
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key] = state[key].to(device)


def evaluate_dev(model, extractor, optimizer, dev):
    # Score a half-precision copy with the same decoder as eval.evaluate_ctc.
    # Offload the Adam moments during inference while leaving optimizer parameters in place.
    move_adam_moments(optimizer, "cpu")
    torch.cuda.empty_cache()
    with torch.random.fork_rng(devices=[]):
        inference = Wav2Vec2ForCTC(deepcopy(model.config)).half()
    inference.load_state_dict(model.state_dict())
    inference.to("cuda").eval()
    try:
        predictions = greedy_decode(dev, inference, extractor, dict(enumerate(CTC_LABELS)))
    finally:
        del inference
        torch.cuda.empty_cache()
        move_adam_moments(optimizer, "cuda")
    return score(dev, predictions)


def save_checkpoint(run, epoch, model, extractor):
    checkpoint = run / f"checkpoint-{epoch:02d}"
    checkpoint.mkdir()
    with TemporaryDirectory(prefix="save-", dir=run) as temporary:
        stage = Path(temporary)
        model.save_pretrained(stage, safe_serialization=True)
        extractor.save_pretrained(stage)
        for file in stage.iterdir():
            publish_file(file, checkpoint)
    return checkpoint


def update_best_checkpoints(run, epoch, local, best, save):
    f1, per = local["f1"], local["per"]
    ranks = {"f1": (-f1, per, epoch), "per": (per, epoch)}
    improved = [metric for metric, rank in ranks.items() if metric not in best or rank < best[metric]]
    if not improved:
        return

    checkpoint = save()
    record = {"checkpoint": checkpoint.name, "epoch": epoch, "dev_f1": f1, "dev_per": per, "protocol": VERSION}
    for metric in improved:
        pointer = record
        if metric == "f1":
            pointer = {**record, "baseline_dev_f1": DEV_BASELINE_TEXTGRID_F1,
                       "week5_gate_passed": f1 > DEV_BASELINE_TEXTGRID_F1}
        write_json(run / f"best_by_{metric}.json", pointer)
        best[metric] = ranks[metric]


def seed_training(config):
    if not torch.cuda.is_available():
        raise RuntimeError("The FP16 training recipe requires CUDA")
    torch.set_num_threads(config["cpu_threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])


def load_training_model(checkpoint, config):
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype=torch.float32, use_kernels=config["use_hub_kernels"],
    )
    if model.config.id2label != dict(enumerate(CTC_LABELS)) or model.config.pad_token_id != BLANK_ID:
        raise ValueError("Checkpoint does not use the frozen 39-phone inventory plus blank")
    model.config.update(config["model"])
    model.freeze_feature_encoder()
    if config["activation_checkpointing"]:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    return model, extractor


def make_optimizer(model, config):
    opt = config["optimizer"]
    return torch.optim.AdamW([
        {"params": [param for param in model.wav2vec2.parameters() if param.requires_grad], "lr": opt["encoder_lr"]},
        {"params": list(model.lm_head.parameters()), "lr": opt["head_lr"]},
    ], betas=tuple(opt["betas"]), eps=opt["epsilon"], weight_decay=opt["weight_decay"], foreach=opt["foreach"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("ctc_train.json"))
    config = read_config(parser.parse_args().config)
    seed_training(config)
    checkpoint = ROOT / config["initial_checkpoint"]
    targets = ROOT / config["training_targets"]
    model, extractor = load_training_model(checkpoint, config)

    train, lengths = collect_training_rows(targets, model.config)
    dev = dev_rows()
    batches = length_batches(lengths, config["max_clips_per_batch"], config["max_padded_samples"])
    batch_limit = config["max_train_batches_per_epoch"]
    batches_per_epoch = min(len(batches), batch_limit) if batch_limit is not None else len(batches)
    steps = math.ceil(batches_per_epoch / config["gradient_accumulation"]) * config["epochs"]
    run = ROOT / config["run_root"] / datetime.now(timezone.utc).strftime("ctc-%Y%m%dT%H%M%S-%fZ")
    run.mkdir(parents=True)
    record_run(run, config, checkpoint, targets, train, dev, model)
    print(f"Run directory: {run}", flush=True)

    model.to("cuda")
    optimizer = make_optimizer(model, config)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config["schedule"]["warmup_fraction"]), steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["initial_loss_scale"])

    best = {}
    for epoch in range(1, config["epochs"] + 1):
        ordered = batches.copy()
        random.Random(config["seed"] + epoch).shuffle(ordered)
        print(f"Epoch {epoch}/{config['epochs']}: {batches_per_epoch} length-grouped batches", flush=True)
        summary = train_epoch(model, extractor, optimizer, scheduler, scaler, train, ordered[:batches_per_epoch], config)
        metrics = evaluate_dev(model, extractor, optimizer, dev)
        local = next(row for row in metrics if row["group"] == "Overall" and row["method"] == "TextGrid")
        write_report(run / f"dev-{epoch:02d}.md", f"Epoch {epoch} dev evaluation", "validation", metrics)
        record = {"epoch": epoch, **summary, "lr": scheduler.get_last_lr(), "dev": metrics}
        write_json(run / f"epoch-{epoch:02d}.json", record)
        update_best_checkpoints(run, epoch, local, best, lambda: save_checkpoint(run, epoch, model, extractor))
        print(f"Epoch {epoch}: dev F1 {local['f1']:.2%}, best {-best['f1'][0]:.2%}; "
              f"dev masked PER {local['per']:.2%}, best {best['per'][0]:.2%}", flush=True)


if __name__ == "__main__":
    main()
