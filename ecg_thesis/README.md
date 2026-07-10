# ECG Thesis: Phase 6 UDA Experiments

This project contains ECG arrhythmia classification experiments for unsupervised domain adaptation (UDA). The current public source tree is organized around the Phase 6 pipeline: FCBA late-fusion RR + NSV features with hybrid MK-MMD + MCC adaptation, plus controlled ablations and baseline comparisons.

Generated datasets, checkpoints, metrics, figures, reports, W&B logs, Kaggle outputs, and local agent context are intentionally excluded from git.

## Current Thesis Pipeline

The main Phase 6 run is:

```text
FCBA late-fusion RR + NSV + Hybrid MK-MMD + MCC
```

Canonical Kaggle launcher:

```text
notebooks/fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Canonical config family:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_*.yaml
```

Primary transfer settings:

```text
MIT-BIH -> INCART
MIT-BIH -> SVDB
DS1 -> DS2
DS1 -> INCART
DS1 -> SVDB
```

The target-domain labels must not be used during adaptation. They are used only for final evaluation.

## Repository Layout

```text
ecg_thesis/
  configs/       # YAML configs for Phase 6 main runs, ablations, and baselines
  docs/          # method notes, architecture diagrams, protocol documentation
  notebooks/     # Kaggle launchers for canonical runs and comparisons
  scripts/       # runnable experiment workflows and validation utilities
  src/           # reusable data, model, training, loss, and metric code
  tests/         # lightweight protocol and unit tests
```

Local-only paths are ignored:

```text
data/
outputs/
reports/
wandb/
codex_context/
__pycache__/
.pytest_cache/
```

## Key Notebooks

Main pipeline:

```text
notebooks/fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Useful comparisons:

```text
notebooks/fcba_latefusion_rr_nsv_source_only_eval_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_mkmmd_only_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_mcc_only_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_mcc_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_dan_mkmmd_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_cdan_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_daeac_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_dhrel_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_dynamic_all_domains_kaggle.ipynb
notebooks/fcba_latefusion_rr_nsv_taskalign_all_domains_kaggle.ipynb
```

Architecture ablations:

```text
notebooks/cbam_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
notebooks/se_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
notebooks/fcba_no_rr7_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

## Command-Line Workflows

Run commands from `ecg_thesis/`.

Hybrid MK-MMD + MCC:

```bash
python scripts/phase6_daeac_mcc/00_check_protocol.py --config configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml
python scripts/phase6_daeac_mcc/02_train_hybrid_mkmmd_mcc.py --config configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml
```

DAN/MK-MMD comparison:

```bash
python scripts/phase6_daeac_dan_mkmmd/01_train.py --config configs/phase6_daeac_fcba_latefusion_rr_nsv_dan_mkmmd_mitbih_incart.yaml
```

Adversarial baselines:

```bash
python scripts/phase6_daeac_adversarial/01_train_cdan.py --config configs/phase6_daeac_fcba_latefusion_rr_nsv_cdan_mitbih_incart.yaml
python scripts/phase6_daeac_adversarial/01_train_adda.py --config configs/phase6_daeac_adda.yaml
```

## Verification

Use lightweight checks before pushing source changes:

```bash
python scripts/check_repo.py
pytest tests/test_dan_mkmmd.py tests/test_daeac_adaptation_spec.py tests/test_daeac_prototype_loss_workflow.py
```

Do not run full training as a repository health check. Full experiments are launched through the Kaggle notebooks or explicit Phase 6 scripts.

## Documentation

Useful references:

```text
docs/phase6_daeac_hybrid_ablation_kaggle.md
docs/phase6_daeac_fcba_latefusion_rr_nsv_architecture.svg
docs/phase6_daeac_fcba_block_architecture.svg
docs/phase6_daeac_adaptation_implementation.md
docs/scientific_repo_order.md
```