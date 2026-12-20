# Frozen L2-ARCTIC evaluation protocol

Protocol `l2arctic-v1` fixes the speaker splits, decoding, scoring rules, checkpoint selection, and gold training targets before fine-tuning. Keep these rules fixed for the pretrained baseline and every fine-tuning result.

| Partition | Annotated clips | Speakers | Purpose |
|---|---:|---|---|
| Dev | 899 | MBMPS, NCC, **SVBI**, THV, YBAA, YDCK | Choose settings and checkpoints |
| Test | 900 | NJS, TLV, **TNI**, TXHC, YKWK, ZHAA | One final score for the selected checkpoint |

SVBI and TNI are the Hindi-L1 dev and test speakers, with 150 annotated clips each. The archived zero-shot report was generated before this freeze. It supplies the historical comparison figures. Future development runs read dev only, and the final test reservation is created before the selected checkpoint can access test clips in the evaluator. The source files remain in the corpus directories, so the lock is enforced by the evaluation workflow.

## Grading

Decode the 16 kHz mono WAVs with greedy CTC. Collapse adjacent equal frame labels before dropping blanks. Use the fixed IPA mapping for the pretrained checkpoint and the fixed ARPAbet IDs for the new head. Use every annotated clip in the selected evaluation partition, including clips containing `UNK`.

| Scoring method | Detection | Phone error rate |
|---|---|---|
| Local TextGrid | Align canonical phones and predictions by unit-cost edit distance. Ties prefer diagonal, deletion, then insertion. Compare substitution and deletion flags at the annotated canonical positions. Match insertions one-to-one at the same gap. Human `UNK` remains a positive error. | Compare against human-perceived phones. A human `UNK` may absorb one hypothesis phone or be skipped at zero cost. Exclude it from the denominator. |
| Fu et al. | Use their three pairwise alignments and published detection counts. `err` is the original human label. Unpaired hypothesis insertions are skipped in the human-to-prediction alignment. | Use ordinary edit distance against the human phone sequence, with `err` as a literal token. |

Report micro-averaged precision, recall, F1 and PER for both methods, overall and for Hindi-L1. The TextGrid scorer counts starred human deviations as gold errors even when their base ARPAbet phones match. Track the highest **overall local TextGrid dev F1** and lowest **overall local masked dev PER** separately. For F1 ties, prefer lower masked dev PER and then the earlier epoch. For PER ties, keep the earlier epoch. Use the F1 checkpoint to compare runs and for the week-five gate. It passes by strictly beating the frozen overall dev F1 baseline of 32.24%, using the unrounded baseline for the comparison. Use Fu scoring against the published test targets of 49.29% and about 56%. The Fu dev score applies the same recipe to the 899 local dev clips. The released paper used 897 dev clips. [Fu et al., §§3.1–3.3](https://arxiv.org/pdf/2104.08428)

## Gold targets and initialized head

Use `perceived_phones` from manually annotated training utterances as the CTC target sequence. Fold marked variants to their base ARPAbet phones. Keep perceived substitutions and additions and omit deleted phones. Skip the whole training utterance if it contains `UNK`. The frozen split yields 1,679 eligible utterances and excludes 121. The Speechocean762 scores and sparse edits provide separate supervision from these complete CTC targets.

The initialized checkpoint retains the pinned pretrained Wav2Vec2 encoder weights. Its new linear projection has 40 outputs. ID 0 is the CTC blank and IDs 1–39 follow the fixed ARPAbet inventory order. It starts with seeded random head weights and zero bias. Blank is used by CTC and does not appear in the training targets.

```powershell
python -m training.ctc_setup
python -m eval.score_l2arctic_pretrained
```

The setup writes `data/processed/l2arctic_ctc_train.parquet` and `data/models/l2arctic-ctc-arpabet39-init`. The baseline scoring command reads the saved dev predictions and writes `data/reports/l2arctic_pretrained_dev.md`.

## Fine-tuning

From the repo root with `bolo` active, run the trainer with its JSON configuration.

```powershell
python -m training.train_ctc --config training/ctc_train.json
```

The trainer groups similar-length clips and shuffles batch order each epoch. Clips longer than the grouping budget get their own batch. It freezes the convolutional audio front-end, uses FP16 autocast with gradient scaling and FP32 master weights, and applies Wav2Vec2's built-in time masking during training. AdamW gives the pretrained trainable layers and CTC head separate learning rates with linear warmup and decay. [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) · [Wav2Vec2 configuration](https://huggingface.co/docs/transformers/model_doc/wav2vec2)

Each run in `data/runs` contains its effective config, model config, Git commit and dirty status, source snapshot, and hashes of the train/dev inputs. The epoch reports contain both frozen scorers. `best_by_f1.json` names the F1 checkpoint and records the week-five gate outcome. `best_by_per.json` names the PER checkpoint. Both files can point to the same checkpoint directory. The optional `max_train_batches_per_epoch` config key can shorten a smoke run while keeping the full dev evaluation.

### Kaggle checkout

In a Kaggle notebook with Internet enabled, run this in a shell cell to clone the public code into `/kaggle/working/bolo_coach`.

```bash
git clone https://github.com/tanushKGP29/bolo_coach.git /kaggle/working/bolo_coach
```

Run training from the checkout root. Supply the manifests and CTC targets under `data/processed`, their WAVs under `data/interim`, the dev TextGrids under `data/raw/l2arctic_release_v5.0/<speaker>/annotation`, and the initialized checkpoint at the path in `training/ctc_train.json`. The manifest WAV paths resolve from the checkout root on both Windows and Kaggle. Test clips can stay outside the Kaggle training session.

### RTX 4060 memorization check

```powershell
python -m training.debug_ctc --config training/ctc_debug.json
```

This check trains on a fixed 50-clip sample of gold training data with masking and dropout disabled. It measures loss and greedy phone recognition on those same clips. The output at `data/reports/rtx4060_ctc_memorization.md` records the fit and these memory measurements.

| RTX 4060 workload | Peak PyTorch allocated | Peak PyTorch reserved | Peak whole device (sampled) |
|---|---:|---:|---:|
| 50-clip training debug | 4,831 MiB | 5,008 MiB | 5,144 MiB |
| Live app inference | Pending | Pending | Pending |

For a trained checkpoint, score dev with `python -m eval.evaluate_ctc <checkpoint>`. This records both methods and a receipt tied to the exact checkpoint. After selection, the explicit `--final` option requires that dev receipt and reserves the single final test run. The reservation survives a failure after test access so an interrupted run cannot silently become a second test attempt.
