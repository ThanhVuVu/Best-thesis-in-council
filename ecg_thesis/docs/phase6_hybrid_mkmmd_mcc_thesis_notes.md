# Phase 6 Hybrid MK-MMD + MCC Thesis Notes

## Purpose

This document summarizes the canonical Phase 6 Kaggle launcher for thesis slides and for future agents that need a precise, human-readable explanation of the run.

Canonical notebook:

```text
ecg_thesis/notebooks/fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

The notebook is a launcher. The scientific behavior is defined by repository configs, scripts, and source code. It runs the Phase 6 FCBA late-fusion RR + NSV pipeline with Hybrid MK-MMD + MCC adaptation across five domain scenarios.

## Scientific Problem

The task is beat-level ECG arrhythmia classification under unsupervised domain adaptation. A labeled source ECG domain is available for supervised learning, while the target domain is available during adaptation without labels. Target labels are used only after training for final evaluation.

The motivation is cross-database domain shift: ECG morphology, rhythm statistics, acquisition settings, patient population, and class priors can differ between MIT-BIH/DS1 and DS2, INCART, or SVDB. A source-only classifier can therefore lose performance when deployed on a target database.

## Contributions To Present

1. FCBA late-fusion RR + NSV architecture for combining morphology and rhythm information.
2. Hybrid MK-MMD + MCC adaptation to reduce source-target feature mismatch and encourage target decision structure.
3. Multi-scenario cross-domain evaluation over DS1 to DS2, DS1 to INCART, DS1 to SVDB, MIT-BIH to INCART, and MIT-BIH to SVDB.
4. Strict validation and evaluation protocol that avoids target-label leakage during adaptation.

## Notebook Workflow

The notebook performs these steps:

```text
1. Clone repository and install dependencies.
2. Copy the NSV RR record-split bundle from Kaggle input.
3. Copy the required source-pretrained checkpoints.
4. Validate all scenario configs.
5. Run Hybrid MK-MMD + MCC adaptation and target-test evaluation for each scenario.
6. Package output artifacts.
```

Scenario definitions:

| Scenario | Config | Checkpoint prefix |
|---|---|---|
| `ds1_ds2` | `configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_ds2.yaml` | `daeac_fcba_rr_nsv_hybrid_mkmmd_mcc_ds1_ds2` |
| `ds1_incart` | `configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_incart.yaml` | `daeac_fcba_rr_nsv_hybrid_mkmmd_mcc_ds1_incart` |
| `ds1_svdb` | `configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_svdb.yaml` | `daeac_fcba_rr_nsv_hybrid_mkmmd_mcc_ds1_svdb` |
| `mitbih_incart` | `configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml` | `daeac_fcba_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart` |
| `mitbih_svdb` | `configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_svdb.yaml` | `daeac_fcba_rr_nsv_hybrid_mkmmd_mcc_mitbih_svdb` |

## Notebook Cells And Exact Runtime Actions

The canonical notebook has 14 cells. Treat this as the exact launch-order contract.

| Cell | Type | Exact action |
|---|---|---|
| 0 | Markdown | Declares the notebook as Phase 6 DAEAC Hybrid MK-MMD + MCC FCBA RR Late-Fusion NSV for all domain scenarios. |
| 1 | Code | Imports `Path`, `json`, `os`, `shutil`, `subprocess`, `sys`, `numpy`, `pandas`; sets `PYTHONUNBUFFERED=1`; defines `REPO_URL`, `BRANCH`, `SCENARIOS`, `WORK`, `REPO`, and `ECG`. |
| 2 | Markdown | Section heading: clone repo and install. |
| 3 | Code | Clones `/kaggle/working/Best-thesis-in-council` from `REPO_URL` and `BRANCH` if missing; changes directory to `ecg_thesis`; installs `requirements.txt`; runs `python scripts/check_repo.py`. |
| 4 | Markdown | Section heading: copy NSV RR bundle. |
| 5 | Code | Finds exactly one Kaggle input folder containing `record_split_manifest.json`; copies all `.npz` files and the manifest into `data/processed/phase6_daeac_record_splits_nsv`; asserts required files, `class_names == ['N', 'S', 'V']`, presence of `rr_features`, and `rr_features.shape == (len(x), 7)`. |
| 6 | Markdown | Section heading: copy required pretrain checkpoints. |
| 7 | Code | Finds exactly one copy of each required checkpoint in `/kaggle/input`; copies them to the output paths expected by the configs. |
| 8 | Markdown | Section heading: validate all configs. |
| 9 | Code | Runs `scripts/phase6_daeac_paper/00_validate_data.py --config <scenario_config>` for each scenario. |
| 10 | Markdown | Section heading: run Hybrid MK-MMD + MCC adaptation and evaluate target test. |
| 11 | Code | Runs `02_adapt_uda.py`, loads `metrics/daeac_uda_train_summary.json`, resolves `best_checkpoint`, runs `03_eval.py --dataset target`, reads target metrics/confusion paths, and writes the all-domain summary CSV. |
| 12 | Markdown | Section heading: package outputs. |
| 13 | Code | Creates `/kaggle/working/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_outputs.zip` from all matching scenario output folders and the all-domain summary CSV. |

## Kaggle Inputs And Assertions

The notebook expects exactly one attached Kaggle input directory containing:

```text
record_split_manifest.json
ds1_train.npz
ds1_val.npz
mitbih_train.npz
mitbih_val.npz
ds2_train.npz
ds2_val.npz
ds2_test.npz
incart_train.npz
incart_val.npz
incart_test.npz
svdb_train.npz
svdb_val.npz
svdb_test.npz
```

For each required `.npz`, the notebook asserts:

```text
class_names == ["N", "S", "V"]
"rr_features" exists
rr_features.shape == (len(x), 7)
```

The notebook also expects exactly one copy of each source-pretrained checkpoint:

| Checkpoint filename | Destination path | Used by scenarios |
|---|---|---|
| `daeac_fcba_rr_nsv_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_sqrtw/checkpoints/daeac_fcba_rr_nsv_sqrtw_base_best.pt` | `ds1_ds2`, `ds1_incart`, `ds1_svdb` |
| `daeac_fcba_rr_nsv_mitbih_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_mitbih_sqrtw/checkpoints/daeac_fcba_rr_nsv_mitbih_sqrtw_base_best.pt` | `mitbih_incart`, `mitbih_svdb` |

Resolved scenario contract:

| Scenario | Source train | Source val | Target unlabeled | Target val | Target test | Init checkpoint | Output dir |
|---|---|---|---|---|---|---|---|
| `ds1_ds2` | `ds1_train.npz` | `ds1_val.npz` | `ds2_train.npz` | `ds2_val.npz` | `ds2_test.npz` | `daeac_fcba_rr_nsv_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_ds2` |
| `ds1_incart` | `ds1_train.npz` | `ds1_val.npz` | `incart_train.npz` | `incart_val.npz` | `incart_test.npz` | `daeac_fcba_rr_nsv_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_incart` |
| `ds1_svdb` | `ds1_train.npz` | `ds1_val.npz` | `svdb_train.npz` | `svdb_val.npz` | `svdb_test.npz` | `daeac_fcba_rr_nsv_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_ds1_svdb` |
| `mitbih_incart` | `mitbih_train.npz` | `mitbih_val.npz` | `incart_train.npz` | `incart_val.npz` | `incart_test.npz` | `daeac_fcba_rr_nsv_mitbih_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart` |
| `mitbih_svdb` | `mitbih_train.npz` | `mitbih_val.npz` | `svdb_train.npz` | `svdb_val.npz` | `svdb_test.npz` | `daeac_fcba_rr_nsv_mitbih_sqrtw_base_best.pt` | `outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_svdb` |

## Data And Preprocessing

Primary processed bundle:

```text
data/processed/phase6_daeac_record_splits_nsv
```

Key data settings:

```text
class_names: ["N", "S", "V"]
num_classes: 3
input_key: auto
label_key: y
rr_mode: real
rr_features_key: rr_features
return_rr_features: true
morphology_only: true
runtime_target_split: prebuilt train/val/test NPZ files
```

The base config still contains historical metadata:

```text
target_protocol: first5_adapt_full_test
target_split_seconds: 300.0
```

Do not interpret this notebook as creating or running a first-5-minute split.
The canonical notebook does not call a first-5 preprocessing script. It copies
an already prepared NSV RR bundle and uses the explicit files listed in each
scenario: `*_train.npz` for unlabeled target adaptation, `*_val.npz` for
V-Measure monitoring logits, and `*_test.npz` for final evaluation.

The model receives morphology input and real RR features. Target adaptation data is loaded with `DAEACTargetUnlabeledDataset`, which does not return labels during adaptation.

For slides, present preprocessing as:

```text
raw ECG records -> beat windows -> N/S/V label mapping -> prepared record splits
-> morphology input + real RR features -> source train/validation
-> target *_train unlabeled adaptation -> target *_val V-Measure logits
-> target *_test final evaluation
```

## Architecture

Main architecture:

```text
FCBA late-fusion RR + NSV classifier
```

Config-backed settings:

```text
attention: fcba
input_rows: 1
feature_dim: 256
late_fusion.enabled: true
late_fusion.rr_dim: 7
late_fusion.fc1_dim: 128
late_fusion.fc2_dim: 64
dropout: 0.0
```

Slide framing:

```text
morphology branch -> FCBA feature extractor -> ECG embedding
RR feature branch -> late-fusion MLP
fused representation -> classifier logits/probabilities
```

The thesis narrative should emphasize that FCBA models morphology, RR features provide rhythm context, and late fusion combines both without mixing rhythm rows into the morphology input.

## Adaptation Script Data Flow

`scripts/phase6_daeac_paper/02_adapt_uda.py` loads the config recursively, sets the seed, chooses the torch device, and constructs:

| Variable | Dataset class | Path key | Labels visible to training? |
|---|---|---|---|
| `source_ds` | `DAEACDataset` | `data.source_train` | Yes |
| `source_val_ds` | `DAEACDataset` | `data.source_eval` | Yes |
| `target_ds` | `DAEACTargetUnlabeledDataset` | `data.target_unlabeled` | No |
| `target_val_ds` | `DAEACTargetUnlabeledDataset` | `data.target_val` | No |

It then calls:

```text
adapt_daeac(source_ds, target_ds, config, output_dir, device,
            source_val_dataset=source_val_ds,
            target_val_dataset=target_val_ds)
```

Inside `adapt_daeac`, the loaders are:

```text
source_loader: shuffled source training batches
target_inference_loader: complete target-unlabeled pass for pseudo labels
source_val_loader: unshuffled source validation batches
target_val_loader: unshuffled target validation logits for Ericsson V-Measure
```

The target validation loader contributes logits to V-Measure monitoring, but it is still a target-unlabeled dataset during adaptation.

## Pseudo-Label And Center Lifecycle

Before epoch 1:

```text
1. Build FCBA late-fusion RR model and load adaptation.init_checkpoint.
2. Copy model.classifier into aux_classifier.
3. Run the complete target_unlabeled partition through model + aux_classifier.
4. Accept pseudo labels using thresholds N=0.999, S=0.99, V=0.99.
5. Freeze accepted pseudo labels in a pseudo-labeled target dataset.
6. Compute global source centers from source_loader.
7. Compute global pseudo-target centers from accepted target pseudo labels.
8. Refresh mixed centers.
9. Estimate Hybrid MK-MMD gammas and initialize kernel betas when MK-MMD is enabled.
```

During each epoch:

```text
1. Iterate over the frozen pseudo-labeled target loader.
2. Cycle source batches as needed.
3. Compute source classification loss on labeled source batch.
4. Compute local source centers and pseudo-target centers.
5. Compute align, separation, and compaction losses.
6. Draw a separate unlabeled target batch for Hybrid MK-MMD + MCC.
7. Compute total loss, backpropagate, optimizer step, scheduler step.
8. Update MK-MMD QP kernel betas if enabled.
9. Commit source, target, and mixed center memory.
10. Log losses, pseudo-label stats, center diagnostics, and hybrid diagnostics.
11. Evaluate Ericsson V-Measure and save latest/best checkpoint state.
```

At epoch boundary:

```text
1. Copy the current classifier into aux_classifier.
2. Rebuild a complete target pseudo-label snapshot if another epoch remains.
3. If the refreshed pseudo-label set is empty, retain the previous valid snapshot.
```

## UDA Method And Losses

The hybrid configs inherit the base FCBA RR NSV DAEAC adaptation behavior and enable additional Hybrid MK-MMD + MCC terms.

Total objective to present:

```text
L_total = L_daeac_base + lambda_mmd * L_MKMMD + mu_mcc * L_MCC
```

The base DAEAC objective used here is not a single opaque term. In the training
code it expands to:

```text
L_daeac_base =
  L_cls
  + lambda_align * L_align
  + lambda_sep * L_sep
  + lambda_comp * L_comp
```

For the canonical FCBA RR NSV configs:

```text
lambda_align = beta1 = 0.1
lambda_sep   = beta2 = 0.1
lambda_comp  = beta2 = 0.1
```

Interpretation:

```text
L_cls: supervised source classification loss on labeled source beats.
L_align: aligns source and pseudo-labeled target class centers.
L_sep: separates mixed class centers by a configured margin.
L_comp: compacts source and accepted pseudo-target features around mixed centers.
L_MKMMD: aligns source and target feature distributions across selected representation layers.
L_MCC: reduces target prediction ambiguity and class confusion.
```

The center losses depend on source labels and accepted target pseudo labels.
Target ground-truth labels are not used to form these losses during adaptation.

Batch-level implementation:

```text
source_output = model(x_s, rr_features=rr_s, return_dict=True)
z_s = source_output["features"]
loss_cls = source classification loss(source_output, y_s)
z_t = model features for accepted pseudo-target batch

local_source = batch_centers(z_s, y_s)
local_target = batch_centers(z_t, selected_pseudo_t)
source_for_loss, target_for_loss, mixed_for_loss = center_memory.centers_for_loss(...)

loss_align = cluster alignment(source_for_loss, target_for_loss)
loss_sep = separating_loss(mixed_for_loss, margin=5.0)
loss_comp = compacting_loss([z_s, z_t], [y_s, selected_pseudo_t], mixed_for_loss)

target_output = model(unlabeled_target_batch, rr_features=rr_u, return_dict=True)
loss_mmd = MK-MMD(source_output feature layers, target_output feature layers)
loss_mcc = MCC(target_output logits, temperature=2.5)

loss_total =
  loss_cls
  + lambda_align * loss_align
  + lambda_sep * loss_sep
  + lambda_comp * loss_comp
  + lambda_mmd * loss_mmd
  + mu_mcc * loss_mcc
```

Important distinction:

```text
The pseudo-labeled target batch drives DAEAC center losses.
A separate unlabeled target batch drives Hybrid MK-MMD and MCC.
```

Hybrid loss settings:

```text
lambda_mmd: 0.05
mkmmd.estimator: linear_quad
mkmmd.kernel_num: 33
mkmmd.kernel_mul: 1.41421356237
mkmmd.gamma_mode: fixed_median_subset
mkmmd.gamma_sample_size: 4096
mkmmd.beta: qp
mkmmd.layers.gap_embed: 0.5
mkmmd.layers.late_fusion_hidden: 1.0
mcc.mu: 0.05
mcc.temperature: 2.5
```

## Validation Protocol

The adaptation script uses Ericsson V-Measure monitoring with source-validation labels and target-validation logits. The selected checkpoint is the best checkpoint under:

```text
maximum_ericsson_v_measure_source_val_plus_target_val_logits
```

Important leakage rule:

```text
Target labels are hidden during adaptation and are used only by the final evaluation loader.
```

The validation script checks model forward shape, data files, class names, RR feature handling, source/target splits, and target-unlabeled safety.

## Train And Test Protocol

Config validation:

```text
python scripts/phase6_daeac_paper/00_validate_data.py --config <scenario_config>
```

Adaptation:

```text
python -u scripts/phase6_daeac_paper/02_adapt_uda.py --config <scenario_config>
```

The canonical notebook does not pass any learning-rate override. For all five
resolved scenario configs, adaptation uses:

```text
epochs: 50
optimizer: torch.optim.Adam
lr: 0.005
weight_decay: 0.0001
scheduler: torch.optim.lr_scheduler.StepLR
scheduler step_size: 200
scheduler gamma: 0.99
```

Important scheduler detail:

```text
scheduler.step() is called after every optimizer.step() inside the batch loop.
Therefore lr_decay_every_steps=200 means every 200 optimizer steps, not every
200 epochs.
```

Target evaluation:

```text
python -u scripts/phase6_daeac_paper/03_eval.py \
  --config <scenario_config> \
  --checkpoint <best_checkpoint> \
  --method-name <checkpoint_prefix>_best \
  --dataset target
```

The notebook collects per-scenario target metrics into:

```text
outputs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_summary.csv
```

Expected artifacts include checkpoints, adaptation history CSVs, training summaries, target metrics JSON files, target confusion matrices, prediction CSVs, and a packaged output archive.

## Evaluation And Output Contract

`scripts/phase6_daeac_paper/03_eval.py` loads the selected checkpoint and a labeled evaluation dataset. The canonical notebook calls it with:

```text
--dataset target
--method-name <checkpoint_prefix>_best
```

Expected evaluation files per scenario:

```text
metrics/<checkpoint_prefix>_best_target_test_metrics.json
metrics/<checkpoint_prefix>_best_target_test_confusion_matrix.csv
predictions/<checkpoint_prefix>_best_target_test_predictions.csv
```

The notebook summary CSV contains:

```text
scenario
best_epoch
best_v_measure
target_accuracy
target_macro_f1
N_f1
S_f1
V_f1
best_checkpoint
metrics_path
confusion_matrix_path
```

The final packaged zip is:

```text
/kaggle/working/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_outputs.zip
```

## Slide Outline

Use the following slide structure:

1. Problem overview: ECG cross-domain arrhythmia classification.
2. Why this problem: source-only models can fail under database shift.
3. Domain shift evidence: waveform examples, class-prior shift, RR distribution shift, and pre-adaptation embeddings.
4. EDA and preprocessing: N/S/V beats, record-level splits, RR features, target-unlabeled protocol.
5. Architecture: FCBA morphology feature extractor, RR branch, late fusion, classifier.
6. UDA method and losses: DAEAC base plus MK-MMD and MCC.
7. Validation protocol: Ericsson V-Measure, checkpoint policy, no target-label leakage.
8. Train/test protocol: five scenarios, scripts, configs, output artifacts.
9. Baselines and ablations: source-only, MK-MMD only, MCC only, DAN/MK-MMD, adversarial baselines, architecture ablations if reported.
10. Results: target Macro-F1, per-class F1, confusion matrices, and scenario table.
11. Error analysis: classes most often confused and relation to ECG morphology/rhythm.
12. Limitations: preprocessing dependence, class imbalance, database coverage, and need for external clinical validation.

## Do Not Misinterpret

- Do not claim target labels are used during adaptation.
- Do not report smoke outputs as final thesis results.
- Do not mix this NSV pipeline with the paper-faithful/pipeline-1 DAEAC narrative.
- Do not treat the notebook as the source of training logic; it is a launcher over scripts/configs/src.
- Do not describe the label set as `N/S/V/F`; this notebook uses `N/S/V`.
- Do not replace exact configs or script paths with approximate method names when writing agent-facing docs.
