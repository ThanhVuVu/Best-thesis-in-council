# Phase 6 Hybrid MK-MMD + MCC Ablation Summary

This file is a compact companion to `phase6_hybrid_mkmmd_mcc_thesis_notes.md`.
It documents only what each ablation changes relative to the canonical run:

```text
FCBA late-fusion RR + NSV + Hybrid MK-MMD + MCC
```

Canonical notebook:

```text
notebooks/fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Canonical config family:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_*.yaml
```

All ablations below keep the same high-level Phase 6 NSV protocol unless stated
otherwise:

```text
label set: N/S/V
domain scenarios: ds1_ds2, ds1_incart, ds1_svdb, mitbih_incart, mitbih_svdb
target labels during adaptation: hidden
final target labels: evaluation only
validation: Ericsson V-Measure source-val plus target-val logits
```

## Ablation Matrix

| Ablation | What changes from canonical hybrid | What stays the same | Main question answered |
|---|---|---|---|
| CBAM attention | Replaces FCBA attention with CBAM while keeping RR late fusion and Hybrid MK-MMD + MCC. | NSV label set, RR late fusion, five scenarios, loss weights, validation/eval protocol. | Is FCBA better than a standard CBAM-style attention block? |
| SE attention | Replaces FCBA attention with SE while keeping RR late fusion and Hybrid MK-MMD + MCC. | NSV label set, RR late fusion, five scenarios, loss weights, validation/eval protocol. | Is FCBA better than channel-only SE recalibration? |
| MCC only | Keeps FCBA RR architecture but disables MK-MMD by setting `lambda_mmd: 0.0`; MCC remains active with `mu: 0.05`. | Base DAEAC losses, RR late fusion, five scenarios, target-label hiding, V-Measure selection. | How much of the gain comes from MCC alone? |
| MK-MMD only | Keeps FCBA RR architecture but disables MCC by setting `mcc.mu: 0.0`; MK-MMD remains active with `lambda_mmd: 0.05`. | Base DAEAC losses, RR late fusion, five scenarios, target-label hiding, V-Measure selection. | How much of the gain comes from distribution alignment alone? |
| No RR | Keeps FCBA and Hybrid MK-MMD + MCC, but removes RR late fusion. | NSV label set, five scenarios, target-label hiding, Hybrid MK-MMD + MCC concept. | Does explicit RR/rhythm information improve cross-domain adaptation? |

## CBAM Attention Ablation

Notebook:

```text
notebooks/cbam_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Config family:

```text
configs/phase6_daeac_cbam_latefusion_rr_nsv_hybrid_mkmmd_mcc_*.yaml
```

Representative config:

```text
configs/phase6_daeac_cbam_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml
```

Implementation delta:

```text
extends: phase6_daeac_cbam_latefusion_rr_nsv_<source>_sqrtw.yaml
attention: cbam
late_fusion: enabled
hybrid_mkmmd_mcc.enabled: true
lambda_mmd: 0.05
mcc.mu: 0.05
mcc.temperature: 2.5
```

The MK-MMD settings match the canonical hybrid:

```text
estimator: linear_quad
kernel_num: 33
kernel_mul: 1.41421356237
gamma_mode: fixed_median_subset
beta: qp
layers:
  gap_embed: 0.5
  late_fusion_hidden: 1.0
```

Use in slides:

```text
Architecture ablation: FCBA vs CBAM under identical UDA loss/protocol.
```

## SE Attention Ablation

Notebook:

```text
notebooks/se_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Config family:

```text
configs/phase6_daeac_se_latefusion_rr_nsv_hybrid_mkmmd_mcc_*.yaml
```

Representative config:

```text
configs/phase6_daeac_se_latefusion_rr_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml
```

Implementation delta:

```text
extends: phase6_daeac_se_latefusion_rr_nsv_<source>_sqrtw.yaml
attention: se
late_fusion: enabled
hybrid_mkmmd_mcc.enabled: true
lambda_mmd: 0.05
mcc.mu: 0.05
mcc.temperature: 2.5
```

Use in slides:

```text
Architecture ablation: FCBA vs SE under identical UDA loss/protocol.
```

## MCC-Only Ablation

Notebook:

```text
notebooks/fcba_latefusion_rr_nsv_mcc_only_all_domains_kaggle.ipynb
```

Config family:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_mcc_only_*.yaml
```

Representative config:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_mcc_only_mitbih_incart.yaml
```

Implementation delta:

```text
extends: phase6_daeac_fcba_latefusion_rr_nsv_daeac_<scenario>.yaml
attention: fcba
late_fusion: enabled
hybrid_mkmmd_mcc.enabled: true
lambda_mmd: 0.0
mcc.mu: 0.05
mcc.temperature: 2.5
```

Interpretation:

```text
L_total = L_daeac_base + 0.05 * L_MCC
```

MK-MMD is disabled because `lambda_mmd` is zero. This isolates the target
prediction-structure effect of MCC.

Use in slides:

```text
Loss ablation: MCC without MK-MMD.
```

## MK-MMD-Only Ablation

Notebook:

```text
notebooks/fcba_latefusion_rr_nsv_mkmmd_only_all_domains_kaggle.ipynb
```

Config family:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_mkmmd_only_*.yaml
```

Representative config:

```text
configs/phase6_daeac_fcba_latefusion_rr_nsv_mkmmd_only_mitbih_incart.yaml
```

Implementation delta:

```text
extends: phase6_daeac_fcba_latefusion_rr_nsv_daeac_<scenario>.yaml
attention: fcba
late_fusion: enabled
hybrid_mkmmd_mcc.enabled: true
lambda_mmd: 0.05
mcc.mu: 0.0
mcc.temperature: 2.5
```

Interpretation:

```text
L_total = L_daeac_base + 0.05 * L_MKMMD
```

MCC is disabled because `mcc.mu` is zero. This isolates feature-distribution
alignment without the MCC target decision-structure term.

Use in slides:

```text
Loss ablation: MK-MMD without MCC.
```

## No-RR Ablation

Notebook:

```text
notebooks/fcba_no_rr7_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Config family:

```text
configs/phase6_daeac_fcba_no_rr7_nsv_hybrid_mkmmd_mcc_*.yaml
```

Representative config:

```text
configs/phase6_daeac_fcba_no_rr7_nsv_hybrid_mkmmd_mcc_mitbih_incart.yaml
```

Implementation delta:

```text
extends: phase6_daeac_fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_<scenario>.yaml
data.return_rr_features: false
data.morphology_only: true
model.input_rows: 1
model.late_fusion.enabled: false
adaptation.init_checkpoint: outputs/phase6_daeac_fcba_no_rr7_nsv_<source>_sqrtw/checkpoints/<...>_base_best.pt
mkmmd.layers.gap_embed: 1.0
mkmmd.layers.late_fusion_hidden: 0.0
```

Interpretation:

```text
The model no longer receives the 7 RR features and no longer uses the late-fusion hidden layer.
MK-MMD is applied only on gap_embed because late_fusion_hidden is absent.
```

Use in slides:

```text
Feature ablation: morphology-only FCBA vs FCBA + RR late fusion.
```

## Recommended Slide Table

For the defense deck, summarize these ablations in one compact table:

| Method | Attention | RR late fusion | MK-MMD | MCC | Purpose |
|---|---|---:|---:|---:|---|
| Main Hybrid | FCBA | Yes | Yes | Yes | Full proposed method |
| CBAM Hybrid | CBAM | Yes | Yes | Yes | Attention ablation |
| SE Hybrid | SE | Yes | Yes | Yes | Attention ablation |
| MCC only | FCBA | Yes | No | Yes | Loss ablation |
| MK-MMD only | FCBA | Yes | Yes | No | Loss ablation |
| No RR Hybrid | FCBA | No | Yes | Yes | Rhythm-feature ablation |

Report all rows with the same metric family as the main method:

```text
target Macro-F1
N/S/V per-class F1
confusion matrix
best epoch
best Ericsson V-Measure
```

## Do Not Misinterpret

- These ablations are not new pipelines; they are controlled changes around the canonical hybrid.
- Do not mix these ablations with the older paper-faithful/pipeline-1 DAEAC narrative.
- Do not compare results across different target-label usage rules.
- Do not compare full training results with smoke-only outputs.
- For `no_rr`, do not say MK-MMD still aligns `late_fusion_hidden`; that layer weight is set to `0.0`.
