# Confirmed statistical anomalies — binding facts for all manuscript text and figures

Each item below was verified by direct recomputation from the files on disk (not inferred from notebook prose).
Manuscript text MUST be consistent with these. Where a fact contradicts an instruction elsewhere, this file wins.

## A. Target domain D4 (MIDRC) is single-class — most D4 metrics are artefacts
- D4 ground truth is COVID for every image. Verified on `eval_metrics.csv` for all five models (to 4 dp):
  - `F1` (weighted) on D4 = 2h/(1+h) where h = COVID hit rate (= `Sensitivity` = `MIDRC_hit_rate`). It is a monotone transform of h and carries no extra information. PPV of the COVID class is 1 by construction.
  - `Specificity` on D4 = (1+h)/3 exactly — a macro-average over three classes in which the COVID class is undefined (no negatives) and the other two classes have no positives. It is NOT specificity. NEVER report or interpret D4 specificity.
  - `PPV` on D4 = 1/3 exactly for every model (same artefact). NEVER report it.
  - MCC, AUC-ROC, Cohen's kappa are NaN on D4 (undefined). Say so.
- The only informative D4 quantities: hit rate h (call it "COVID detection rate" or "sensitivity"), its bootstrap 95% CI, and the mean softmax confidence. F1 may be shown only as the derived value with the identity stated once.
- D4 hit counts: ResNet-50 273/360, DenseNet-121 257/360, EfficientNet-B3 305/360, VGG-16 243/360, ViT-B/16 293/360.
- D4 bootstrap CIs (forest plot, n_boot = 500, F1 scale): resnet50 0.861 [0.831,0.889]; densenet121 0.833 [0.798,0.864]; efficientnet_b3 0.918 [0.896,0.938]; vgg16 0.806 [0.773,0.839]; vit_b_16 0.898 [0.875,0.927]. Convert to hit-rate scale via h = F1/(2−F1) if reporting on the hit-rate scale.
- Sample size: v6 main evaluation used n = 360 D4 images (`dataset_stats.csv`, integer hit counts). The manuscript's "361" must become 360.
- v7 ablation D4 evaluation used n = 372 (recursive glob picked up 12 extra files): the ablation D4 F1 values 0.8554/0.8589/0.8447 imply integer hits only at n = 372 (278/280/272). Disclose that the ablation's D4 set (n = 372) differs from the main evaluation's (n = 360); do not present them as the same test set.

## B. Source-domain metrics on the balanced 3-class test set
- Test set is balanced (450 per class). Macro `Sensitivity` = accuracy, and macro `Specificity` = (1 + accuracy)/2 exactly. These two columns add nothing beyond accuracy/F1. Report F1, MCC, AUC, kappa; if sensitivity/specificity are shown, footnote the identity or drop specificity.

## C. Multiple comparisons
- `bonferroni_pvalues.csv` multiplied raw DeLong p by 20 (ordered pairs) although there are 10 unordered pairs. Method text says 10 pairs, alpha = 0.005. Correct 10-pair Bonferroni: corrected p = 10 × raw. Raw p: rn50–vit 0.00349 → corrected 0.035 (SIGNIFICANT at 0.05); rn50–vgg16 0.0417 → 0.417 (ns); dn121–vit 0.0267 → 0.267 (ns); all others ns. Report the 10-pair correction (one pair survives: ResNet-50 vs ViT-B/16), and note the CSV's factor-20 correction as a superseded computation. Holm gives the same single survivor.
- Severity post-hoc: alpha = 0.05/3 = 0.0167 — correct as reported.

## D. Sampling ablation (Scenarios A/B/C) — three design caveats that MUST be disclosed
1. Different training protocols: A and B (notebook v7) — 35 epochs, no early stopping, checkpoint = best validation F1, AdamW lr 1e-4 (A) / ABLATION_LR (B), weight decay 1e-4, no warmup, no gradient clipping. C (notebook v6) — early stopping on validation loss (patience 7; ResNet-50 stopped at epoch 18), checkpoint = lowest validation loss, lr 5e-5, weight decay 1e-5, 5 warmup epochs, gradient clipping 1.0. The Method's "identical configuration" claim is false for the ablation; state the actual protocols.
2. Each scenario's Source F1 and bootstrap CI were computed on that scenario's OWN held-out test split (different images, and test-set composition itself depends on the sampling strategy). CIs are not directly comparable across scenarios.
3. The "shared test set" permutation test evaluated A and B on C's test split, but 487/1350 (36.1%) of C's test images (D1 18%, D2 29%, D3 61%) were in A's TRAINING set (B's split is not on disk; sampled from the same pool, so similar overlap is likely). The permutation p-values are therefore contaminated and must not be presented as a clean confirmatory test. Report them, if at all, with this caveat, and rest the conclusion on the own-split point estimates + CIs. Back-calculated shared-set F1: A 0.889, B 0.924, C 0.956.
4. Cross-notebook contradiction: v6 `ablation_study.csv` (different ResNet-50 checkpoints, budget-matched) reports K-Means vs Random on D4 F1 0.929 vs 0.864 (+0.064) and D4 ECE 0.048 vs 0.146; v7 reports Scenario C vs A on D4 exactly 0.855 vs 0.855 (0.000). Same intervention, opposite transfer conclusion. Disclose as run-to-run variability across checkpoints and D4 set sizes (360 vs 372); do not claim "the source-domain gains did not transfer" as settled — say the transfer effect was not consistent across runs.
5. D4 ECE promised in Method is available ONLY in v6 `ablation_study.csv` (raw: Random 0.146, K-Means 0.048; after temperature scaling: Random 0.066, K-Means 0.023; source raw 0.044/0.046). Report it in the ablation/calibration subsection with the checkpoint caveat.
- Bootstrap iterations: ablation source CIs used 1,000; D4 CIs and the D4 five-model comparison used 500 and the latter is a bootstrap-difference test (not a permutation test). Method text must say so.

## E. Proxy severity / boundary
- "Model confidence" in code = max softmax probability (not P(COVID)). Method currently says "COVID class prediction probability". Align the Method to max-softmax. The two differ only on the misclassified images (6 of 450).
- The Residual-cluster effect is a tail effect: medians are 0.995–0.999 in all clusters; the Kruskal–Wallis result is carried by ~10 low-confidence Residual images. Report median (IQR) alongside mean ± SD and say the effect is in the lower tail.
- Recomputed cluster sizes 162/189/99 vs archived 161/190/99 (one image moves between Acute and Transitional; Residual identical). Conclusions unchanged; use the recomputed values consistently (they match the regenerated figures).
- "COVID accuracy" per cluster is single-class recall (161/162, 188/189, 95/99). Call it "COVID recall".
- Boundary test: the hypothesis was directional (boundary < core) but the observed difference is in the OPPOSITE direction. Report the two-sided p = 0.897 as primary (one-sided p = 0.552 may be mentioned as the pre-specified test), Cohen's d = 0.09.
- Spearman rho = 0.014 (n = 450) has 95% CI approximately [−0.08, +0.11] (Fisher z). Report the CI.
- Cohen's d was computed with population SD and equal-weight pooling; Hedges-style pooled d differs by ≤0.016 — no label changes. Fine to keep, but say "Cohen's d (pooled SD)".

## F. XAI
- EVERY XAI metric (IoU, JSD, AUDC, AUIC, for all models and methods) was computed on ONE test image (COVID-1001.png; code: `sample_img_paths[0]`). This is a single-image case study, not a population estimate. The manuscript must say "n = 1" explicitly, must not report these as model-level performance, and must frame the XAI subsection as a qualitative/illustrative validation with the quantitative protocol demonstrated on one case. Recommend as future work: run over the full D3 test split.
- The reference mask is the COVID-19 Radiography Database LUNG segmentation mask (code variable named `expert_mask` and figure text "GT Lung Mask" — that naming is the source of the "expert annotation" labels). It is NOT an expert lesion annotation. Captions must say "lung mask".
- SHAP DeepExplainer rows: IoU 0.0000 and JSD 0.4679 identical for all five models = an all-zero/constant attribution map after 0.5×max thresholding (0.4679 is the JSD of an empty/uniform map vs the lung mask). Not a measurement. Report as a protocol failure.
- Insertion/deletion baseline is the image MEAN (constant fill), not a blurred image. Method text must be corrected. Deletion is uninformative for several models (a mean-filled image is still classified COVID with p ≈ 0.76 for ResNet-50 → AUDC ≈ 0.95). AUIC < AUDC for three (model, method) rows; curves are non-monotone. Report AUDC/AUIC as computed but state these limitations; do not rank models by faithfulness.
- JSD uses natural log (upper bound ln 2 = 0.693). State it.
- ViT-B/16 Grad-CAM (IoU 0.0005, JSD 0.652, AUIC 0.304) = near-point saliency; CAM via patch-token reshape is a known failure mode on ViT; not evidence about ViT reasoning.
- The XAI consensus/ensemble (IoU 0.224) is worse than Grad-CAM alone (0.277) — do not report the ensemble as a contribution.

## G. Counts and identifiers
- D3 test n = 450; source test n = 1,350; D4 n = 360 (main) / 372 (ablation); severity clusters 162/189/99; boundary 113/337.
- Domain labels: D1 Normal, D2 Non-COVID Pneumonia, D3 COVID-19 (acute), D4 MIDRC-RICORD-1C.
