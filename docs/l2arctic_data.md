# Speech dataset preparation

Activate the `bolo` environment and run this from the repo root to rebuild both datasets from the local raw inputs.

```powershell
python -m data_tools.rebuild_datasets
```

This regenerates every derived WAV, both Parquet manifests, the Hindi holdout folds, the phone map, the label audit, and the inventory and quality reports. It runs each dataset's validation and verifies that the manifests share a schema. The raw inputs stay in `data/raw`. Pass `--splits` to use a custom L2-ARCTIC split file.

## L2-ARCTIC v5.0 preparation

Run the L2-ARCTIC build on its own with this command.

```powershell
python -m data_tools.build_l2arctic
```

The build checks the extracted read-speech inventory, prepares 16 kHz mono PCM16 WAVs, parses the manual phones tiers, validates the 39-phone base mapping, builds the manifest, assigns speaker splits and Hindi holdout folds, and writes the quality report. The manifest stores repo-relative paths to `data/interim/l2arctic_release_v5.0` and durations from the 16 kHz files. The original recordings stay in `data/raw/l2arctic_release_v5.0`.

| Output | Path |
|---|---|
| Pandas-readable manifest | `data/processed/l2arctic_manifest.parquet` |
| Four Hindi holdout folds, keyed by held-out speaker and speaker ID | `data/processed/l2arctic_hindi_loho_splits.parquet` |
| Model vocabulary and observed label mappings | `data/processed/l2arctic_phone_map.json` |
| Timed source-label diagnostics | `data/reports/l2arctic_annotation_issues.jsonl` |
| Inventory of the original audio and annotations | `data/reports/l2arctic_inventory.md` |
| Inventory, error counts, and Hindi-L1 breakdown | `data/reports/l2arctic_quality.md` |

The default split follows the published speaker assignments in §3.1. The Hindi-L1 test subset is TNI alone. The local release has 900 annotated test clips and 899 annotated development clips for the listed speakers. Table 1 of the paper reports 900 and 897, respectively. [Published split and counts](https://arxiv.org/pdf/2104.08428)

Detection metrics are defined in §3.3. The local baseline report records both the TextGrid-position score and the test rescore using the released three-alignment recipe. [Fu et al., §3.3](https://arxiv.org/pdf/2104.08428)

### Fine-tuning targets

Use the [frozen evaluation protocol](l2arctic_evaluation.md) for checkpoint selection, both scoring methods, and the final test gate.

| Milestone | Evaluation | Target |
|---|---|---|
| Week 5 gate | Published dev speakers with local TextGrid scoring | Beat the pretrained checkpoint's 32.24% overall F1 |
| Solid outcome | Published test speakers with Fu et al. scoring | Match or exceed 49.29% F1 |
| Stretch | Published test speakers with Fu et al. scoring | Reach about 56% F1 (Fu et al. best was 56.08%) |

The pretrained checkpoint scores 33.53% test F1 with local scoring and 39.01% with Fu et al. scoring. Select checkpoints on dev and report Hindi-L1 gains separately for SVBI on dev and TNI on test. If the published test targets remain out of reach, report the measured Hindi-L1 changes and the error analysis. [Fu et al., Table 3](https://arxiv.org/pdf/2104.08428)

Pass `--splits path/to/splits.json` with a `name`, a `validation` list, and a `test` list of speaker IDs to use a different protocol. Speakers outside those lists go into training. The build checks the assignment again after reading the manifest in pandas.

`perceived_phones` contains base ARPAbet labels and the explicit `UNK` token for source `err` labels. `perceived_phones_detailed` has the same positions and includes starred variants such as `R*`. The error records retain the original labels and timings. `perceived_complete` identifies annotated sequences without `UNK`. Unannotated rows contain forced-aligned canonical phones and have null perceived sequences and errors.

Run the leave-one-Hindi-speaker-out experiments after reporting the single final test. Some folds include TNI in training. Train separately for each fold and report its results apart from the primary benchmark. The three other Hindi speakers join training and the non-Hindi assignments follow the base split. Select the fold by its `held_out_hindi` speaker ID, then join the assignments to utterances by `speaker`. For example, the ASI fold can be loaded with pandas.

```python
import pandas as pd

manifest = pd.read_parquet("data/processed/l2arctic_manifest.parquet")
folds = pd.read_parquet("data/processed/l2arctic_hindi_loho_splits.parquet")
assignments = folds.loc[folds["held_out_hindi"].eq("ASI")].set_index("speaker")["split"]
fold_manifest = manifest.assign(split=manifest["speaker"].map(assignments))
hindi_test = fold_manifest.query("split == 'test' and l1 == 'Hindi' and annotated")
```

Run the parser tests with `python -m unittest discover -s tests -v`. The timed substitution test uses an in-memory fixture.

## Speechocean762 preparation

```powershell
python -m data_tools.build_speechocean762
```

The build reads the local Hugging Face Parquet shards, extracts their validated 16 kHz mono PCM16 WAVs into `data/interim/speechocean762/wav`, and preserves the original speaker-disjoint `train` and `test` splits. It writes `data/processed/speechocean762_manifest.parquet` with the same schema as L2-ARCTIC and `data/reports/speechocean762_inventory.md` with split, speaker, duration and label counts.

Speechocean762 rows have `annotated=True` because they carry human scores. The nullable `scores` field holds the sentence ratings and word scores with per-phone accuracy. Sparse errors carry a zero-based `canonical_index` and a `perceived_tokens` list. One record can describe several perceived phones. The original label is retained in `raw_label`. The source lacks event times and full perceived sequences, so those fields are null and `perceived_complete` is false. The source `<unk>` marker yields `UNK`. A phone absent from the shared vocabulary also yields `UNK`, with the original token recorded in the inventory.
