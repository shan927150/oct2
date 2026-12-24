# Clean OCT split

Rules from the 2026-10-30 meeting, as a separate data version. `src/data.py` is unchanged, so archived runs keep the old split and normalization. Phase 1 builds and reports the split on CPU. Phase 2 (new Stage 1 training) reads it through `oct_clean.load`.

## Run on Delta

```bash
out=/u/yli103/oct2-pathway2-runs/A/clean_split_v1
bash experiments/oct_clean_split/submit.sh "$out"
git rev-parse HEAD > "$out/commit.txt"
```

Defaults: data root `/u/yli103/mi_attack_oct/data/OCT2017`, pool cap 40,000 images, target and shadow size 2,000, 5 shadows, seed 42005 (the v4.1 settings).

## Steps

| Step | Rule |
| --- | --- |
| Grouping | numeric patient ID from the file name as an integer, no class prefix |
| Pool | whole patients in random order until the cap |
| Split | `make_group_split_indices` from `src/split.py`. Shadows may share images, as before |
| Overlap | numeric ID and file md5. Within a model, an image in train whose ID or md5 is in its test is dropped from train. Across models, a shadow image whose ID or md5 is in the target sets is dropped from that shadow |
| Normalization | mean and std of each model's full training set, applied to its train and test. Subset retrains of a model keep the full model's statistics |

The meeting fixed training-only statistics and test priority within a model. Numeric-ID grouping, target priority across models and per-model statistics are our choices.

## Output

| File | Content |
| --- | --- |
| manifest.csv | index, path, class, numeric patient ID, md5 of every pool image |
| images_uint8.npy | pool images, 128 × 128 grayscale, manifest order |
| clean_split.json | target and shadow train and test indices into the manifest, `norm` per model, `meta` |
| report.json | file and ID counts, duplicate md5 groups, overlap before and after the drop, target train against shadow test before the drop, set sizes and IDs by class before and after, removed rows, normalization, sha256 of the three files above |

`oct_clean.load(out, 'target')` or `oct_clean.load(out, k)` returns normalized `(X_train, y_train, X_test, y_test)` with shape `[n, 1, 128, 128]`.
