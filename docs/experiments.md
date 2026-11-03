# Severstal steel defects with DINOv3: experiment log

What was tried, what it scored, and what we learned. The machine-readable record is
`outputs/results.json` (entries `B*`, `C*`, `D*`, `E1`-`E31`, `KAGGLE_SUBMISSIONS`); every
number below comes from there. Last updated 2026-10-28.

## Task and scoring

- **Data:** 12,568 labelled 256x1600 grey steel strips, 4 defect classes; 5,506 competition test images.
- **Our splits:** `train12k` (12,068) for training, `holdout` (500) never trained on. Early work used an 8.8k train / val / test split.
- **Metric:** mean Dice over every (image, class) pair. An empty pair scores 1 if nothing is predicted and 0 otherwise, so one false pixel zeroes the pair. About 86% of pairs are empty.
- **Kaggle:** private score is the target; public is a smaller, noisier subset. 1st place: 0.90883 private.

## Current best

| | Private | Public |
|---|---|---|
| Best ensemble, V79 + C-RADIO (E32, 6 members) | **0.90911** | 0.91813 |
| Previous best ensemble, V79 | 0.90874 | 0.91567 |
| Best single model, C-RADIOv4-SO400M LoRA (E31) | **0.90766** | 0.91947 |
| Previous best single, soft-target ViT-B (V95) | 0.90695 | 0.91882 |
| 1st place | 0.90883 | 0.92124 |

- **V79:** ViT-B full fine-tune + ViT-S LoRA r16 + ViT-S LoRA r8 + ViT-S sigmoid/BCE + ViT-B LoRA warm head trained with pseudo labels. Uniform average, 3-view TTA (none / h-flip / v-flip), bilinear upsampling, pixel thresholds `[.65, .60, .65, .58]`, min area `[630, 1470, 1050, 3150]`.
- **Soft ViT-B:** ViT-B LoRA r16 (all 6 linear layers), 10-epoch frozen warm head, soft targets, no class weights, round-1 pseudo labels. Thresholds `[.51, .43, .44, .32]` / `[1050, 2450, 1750, 5250]`.

**Caveat:** about 70 submissions were judged on the private score, so the best private numbers carry selection luck. Had we selected by public score, as competitors had to, our best (V83, public 0.91824) would score 0.90811 private.

## The pipeline

1. **Backbone:** DINOv3 ViT-S/16 or ViT-B/16 (Meta's weights, distilled from their 7B model), fine-tuned with LoRA rank 16 on all six linear layers per block (`q,k,v,o,up,down`), alpha 32. Most members are LoRA; one V79 member (the original ViT-B) is a full fine-tune. Once LoRA covers all six layers it matches full fine-tuning (E10: ViT-S, 0.687 full vs 0.689-0.691 LoRA at ranks 4-32), so the earlier "full FT beats LoRA" result (B6 vs B7/B9) was an artefact of LoRA touching only q/k/v, about a quarter of each block's weights (E6).
2. **Head (`HeadNet`, `spatial_head.py`):** reads blocks 2, 5, 8, 11 (LayerNorm'd, concatenated), then 1x1 conv, 3x3 conv, 1x1 conv to 80 channels, then PixelShuffle to a stride-4 class map. About 11-13M parameters.
3. **Warm head (LP-FT):** the head is first trained on the *frozen* backbone, then backbone and head train jointly from that head.
4. **Training:** CE + soft Dice (or per-class sigmoid + BCE), blackout augmentation (defects erased and filled with clean steel, label follows), 10 epochs, cosine LR, layer-wise LR decay 0.85.
5. **Targets (since E25):** per-cell class fractions at stride 4 (`--target soft`), no class weights (`--weight-power 0`).
6. **Inference:** 3-view TTA, average probabilities across members, bilinear upsampling to full resolution, per-class pixel threshold, then drop a class from an image if its area is below `min_area`.
7. **Kaggle:** `make_kaggle_bundle.py` writes slim checkpoints. `kaggle_ensemble_cell.py` is the submission cell; it reads `model_id`, `loss` and `head_arch` from each checkpoint, so these keys must survive bundling.

## What moved the Kaggle score (private)

**Changed the decision rule or robustness: these transferred.**

| Change | Effect |
|---|---|
| Per-class thresholds + min area (D1) | 0.87625 -> 0.89542 |
| min area x1.75 | +0.0027 |
| 3-view TTA | +0.00085 |
| Blackout augmentation | 0.89894 -> 0.89933 single |
| First ensemble (2 equal-quality members) | +0.00214 |
| Bilinear upsampling | +0.0003 to +0.0005 |
| Ensemble members on new axes (ViT-B, LoRA r8, sigmoid/BCE) | up to 0.90667 (4 members) |
| Warm head (LP-FT) | +0.00627 ViT-S, +0.00471 ViT-B |
| Tuned ensemble thresholds | +0.00045 (0.90756) |
| One pseudo-label member swapped in (E19) | +0.00118 (0.90874) |
| Soft targets, no class weights (E25, E26) | +0.00107 ViT-S, +0.00089 ViT-B, single model |
| Backbone DINOv3 ViT-B -> C-RADIOv4-SO400M, same recipe (E31) | +0.00071 single model (0.90766), both splits up |
| C-RADIO added to V79 as a 6th member, rate-matched (E32) | +0.00037 private, +0.00246 public (0.90911 / 0.91813) |

**Changed the fit: mostly did not transfer.**

| Change | Effect |
|---|---|
| Strong aug 16 -> 32 epochs | **-0.0059** (local score up, test-set firing up) |
| Lovasz phase (D2) | -0.0081; extended to 13 epochs, worse again |
| Progressive decoder (E15) | won 4.4 sigma on holdout, **lost** on Kaggle (0.89623) |
| Copy-paste augmentation (E13) | no benefit |
| Wrong taps (0, 3, 7, 11) | -0.00421 |
| Weighted ensemble ([1,1,1,1,2]) | -0.00043 |
| 2nd and 3rd pseudo-label members (E21) | -0.00037, -0.00063 |
| Simplex-ETF classifier head (E23) | -0.00024 (tie) |
| Metric-shaped loss (E25 arm B) | -0.00208 |
| Masked-feature continued pretraining (C2) | catastrophic forgetting; stopped at the gate |
| Continued pretraining with DINOv3's own objective (E27) | no damage, but frozen head -0.019 vs stock; stopped at the gate |

## Experiments since E19, in brief

- **E19, pseudo labelling.** The 0.90756 ensemble labelled the test set; kept only pairs all 5 members agree on, with clean pairs requiring max probability < 0.1 (3,402 images). The ViT-B student scored 0.90606 (+0.00182). Swapping it into the ensemble gave 0.90874, the current best.
- **E20, context.** Windowed (512 px) inference loses on holdout, and the test set is 2-8x more context-sensitive than holdout. DINOv3's RoPE needs a position fix for crops: without it, crops see 3.1x patch spacing.
- **E21, why more pseudo members hurt.** Students of one teacher converge: pairwise disagreement fell 8.59% -> 7.78%. Rate-matching the c3 surplus recovered only ~20% of the loss.
- **E22, self-training.** A member labelling its own data gave only +0.0006 (shared teacher: +0.0032), so ~4/5 of the pseudo-label gain is distillation from the stronger teacher.
- **E23, simplex-ETF head.** No difference at matched firing rates. The cosine head fires 94% more c2 at the same threshold, so rate-matching was essential.
- **E24, where the score is lost.** Best single model: train 0.9636, holdout 0.9513, Kaggle 0.9042. Overfitting is small; the drop to Kaggle is distribution shift.
  - **Holdout loss:** masks 61%, missed defects 31%, false alarms 8%.
  - **Masks overshoot** (1.1-1.6x the labelled area), mostly as regional extension, not a thin rim.
  - **Training targets were inflated by construction:** a stride-4 cell counted as defect if *any* of its 16 pixels was (labels +6-23% in area). Class weights also made false-positive pixels the cheapest error.
- **E25, unbiased training.** Soft per-cell targets and no class weights removed the overshoot (area/label 1.41 -> 0.90-1.10) and won on Kaggle (+0.00107, both splits up). Adding a per-pair presence term (arm B) improved masks but lost on presence (-0.00208).
- **E26, soft ViT-B.** Solo +0.00089, making it the best single model (0.90695). As one ensemble member it changed little.
  - **Mechanism, measured:** V79's tuned thresholds already shrink the averaged masks (area/label 1.11 / 1.41 / 1.04 / 1.18), so the soft fix overlaps with them. Reaching exact label size did not raise mask Dice.
  - **Verdict:** do not convert the other members for the ensemble.
- **Presence classifier (2026-08-28, backfilled).** MLP on pooled features. Lost on val: as a veto it caught 36% of false alarms but also 43 true detections, against a 57% break-even.
  - **Caveat:** it was judged on in-distribution data, where false alarms are ~10x rarer than on the test set. Never submitted to Kaggle.
- **E27, continued pretraining with DINOv3's objective.** DINO + iBOT + KoLeo with Gram anchoring to stock, 5 epochs on 17.5k unlabelled images. Details in `continued_pretraining.md`.
  - **It avoided C2's damage:** the linear probe stayed at stock level every epoch, and the weights moved a median 0.4%.
  - **It did not help:** a frozen soft head on the new backbone scored 0.6339 at epoch 10 vs stock 0.6529 (-0.019). Training loss was higher in all 10 epochs, and c3/c4 lower in nearly all. Stopped at the gate; the ~8 hr fine-tune was not run.
  - **Why (measured, `cpt_mech_diag.py`):** not Meta's documented patch-to-CLS collapse, which went the other way. The damage appears only at the full-strip geometry the run never trained on. There, early and middle layers mixed distant patches, and at block 5, the most defect-discriminative tap, defects stood out less (c3/c4 most). On the 224 crops it trained on, those layers were unharmed, and the output layers became more defect-sensitive. If revisited, train at the inference geometry.

- **E28, zero-shot VLMs (2026-10-27).** Can a current local VLM see these defects without training? Holdout strips; reference = an old ViT-S member (presence AUC 0.9997).

  | Model | Presence AUC (0.5 = random) | Behaviour |
  |---|---|---|
  | Qwen3-VL 4B, yes/no | 0.54 (200 strips) | says "defect" on 66% of clean, 74% of defect strips |
  | Qwen3-VL 4B, 2 example crops per class | c3 0.55, c4 0.86 (12 positives) | "no" to every type on all 200 strips |
  | Qwen3.5 4B (thinking off) | 0.43 (60 strips); c3 0.34 with examples | "yes" to nearly everything |
  | WeVisOne-VL-2B (segmentation) | - | predicts a defect on 100% of strips; mask Dice 0.31 |
  | LLMSeg-style loop on Qwen3-VL 4B | - | 27% of defect strips end with a mask (Dice 0.08), 0% of clean |
  | LocateAnything-3B (8-bit) | 0.36-0.40 | ~23 boxes per strip, 19% touch a label |

  Answers follow the prompt, not the image. Zero-shot and in-context use is ruled out; a VLM fine-tuned on our labels as a presence checker is still untested. Scripts `src/vlm_*.py`, results in `outputs/vlm/`.

- **E29, frozen encoders: the fair version of E28 (2026-10-27).** Same frozen probes for each encoder, trained on our labels, scored on all 500 holdout strips.

  | Encoder (frozen) | Patch-probe Dice c1 / c2 / c3 / c4 (mean) | Presence AUC c1 / c2 / c3 / c4 | Any-defect AUC |
  |---|---|---|---|
  | DINOv3 ViT-B/16 | 0.42 / 0.51 / 0.65 / 0.69 (0.568) | 0.905 / 0.993 / 0.970 / 0.999 | 0.949 |
  | DINOv3 ViT-L/16 | 0.43 / 0.32 / 0.65 / 0.68 (0.519) | 0.929 / 0.992 / 0.977 / 0.998 | 0.956 |
  | Qwen3-VL ViT (from WeVisOne-2B) | 0.43 / 0.46 / 0.67 / 0.68 (0.560) | 0.901 / 0.968 / 0.972 / 0.996 | 0.958 |

  - **The VLM's eyes are as good as DINOv3's** on these probes (c2 has only 11 positives, so its differences are noise). E28 failed on the language side: the model sees the defects but cannot be told what counts without training.
  - **But not more complementary than another DINO.** Combining two encoders' presence scores: ViT-B + Qwen 0.965, ViT-L + Qwen 0.969, and the control ViT-B + ViT-L 0.963. Agreement on clean strips is about 0.36 for every pair.
  - **So** a Qwen-ViT member or checker would be roughly one more good member, with the diversity of a different DINOv3 size. Scripts `src/encoder_probe.py`, `src/encoder_compare.py`; results in `outputs/encoder_probe/`.

  **Extended to seven encoders** (same probes; feature time measured locally):

  | Encoder (frozen) | Probe Dice c1 / c2 / c3 / c4 (mean) | Any-defect AUC | s/strip |
  |---|---|---|---|
  | DINOv3 ViT-B/16 | 0.42 / 0.51 / 0.65 / 0.69 (0.568) | 0.949 | 0.039 |
  | DINOv3 ViT-L/16 | 0.43 / 0.32 / 0.65 / 0.68 (0.519) | 0.956 | 0.087 |
  | DINOv3 ViT-H+/16 | 0.48 / 0.43 / 0.66 / 0.71 (0.572) | **0.965** | 0.192 |
  | Qwen3-VL ViT 300M (WeVisOne-2B) | 0.43 / 0.46 / 0.67 / 0.68 (0.560) | 0.958 | 0.087 |
  | Qwen3.8 vision encoder | 0.43 / 0.37 / 0.66 / 0.66 (0.527) | 0.957 | 0.122 |
  | **C-RADIOv4-SO400M** (431M) | 0.47 / 0.54 / 0.68 / 0.68 (**0.591**) | 0.957 | 0.110 |
  | C-RADIOv4-H | 0.50 / 0.43 / 0.69 / 0.69 (0.577) | 0.946 | 0.149 |

  - **Stronger encoders gain where we lose:** c1 Dice +0.05 to +0.08 (H+, both C-RADIOs), c3 +0.02 to +0.04. C-RADIOv4-SO400M has the best mean, DINOv3 H+ the best presence.
  - **Newer is not better for Qwen:** the Qwen3.8 encoder is below the 300M Qwen3-VL one (0.527 vs 0.560).
  - **Complementarity on the test set:** c3 decision disagreement with DINOv3-B at the ensemble's firing rate is 0.113-0.116 for the other DINO sizes and both C-RADIOs, 0.121-0.123 for the Qwen encoders. Nothing is clearly more independent than another DINO.
  - **So** the lever is a backbone upgrade under our recipe, not a VLM second opinion. Picked for E31: C-RADIOv4-SO400M and the Qwen ViT 300M (H+ ruled out as too slow to train).

- **E30, train vs test shift (2026-10-27).** Is the competition test set distinguishable from our training data, and by what?
  - **Very distinguishable:** a logistic domain classifier on frozen ViT-B pooled features separates test from train12k at AUC 0.92 (holdout vs test also 0.92).
  - **Mostly composition:** test has 3x more mostly-black strips (>60% dark: 25.8% vs 8.0%; >30% dark: 35.9% vs 19.5%), median brightness 72 vs 93, lower gradient energy. The steel itself is only slightly darker (96 vs 102 on strips with little black). Single statistics separate weakly (AUC 0.64-0.69), so the classifier also uses texture.
  - **Holdout is train-like** (median P(test) 0.14), consistent with holdout not ranking Kaggle (E12). Test-like training strips carry more defects: any-defect 0.66-0.68 in the most test-like 20% vs 0.44 in the least test-like half.
  - **The test defect rate cannot be estimated this way:** EM prior adjustment gave 0.56-0.999 per class. EM assumes p(x | class) is unchanged between train and test, which a 0.92 domain AUC breaks.
  - **Follow-up 1, a test-like validation:** importance-weighting the holdout by the domain classifier turns the holdout-Kaggle correlation across 10 models from Pearson -0.17 to +0.40 (Spearman -0.13 to +0.32; the most test-like 30% alone: Spearman +0.41), and moves the score level most of the way to Kaggle (0.907-0.930 vs Kaggle 0.891-0.901). Suggestive, not significant: n = 10 models, effective sample ~49 strips.
  - **Follow-up 2, firing by darkness:** the teacher ensemble fires on test *less* often than the train defect rate in every darkness bucket (any class: 0.43 vs 0.50, 0.28 vs 0.56, 0.58 vs 0.65, 0.47 vs 0.56 from least to most dark). No sign that false alarms concentrate on the dark strips that dominate the shift; c4 fires somewhat above the train rate on strips with little black (0.135 vs 0.094).
  - Scripts `src/shift_analysis.py`, `src/shift_followups.py`; results in `outputs/shift/`.

- **E31, backbone upgrade: C-RADIOv4-SO400M and the Qwen3-VL ViT under the soft recipe (2026-10-27/28).** Same two stages as soft ViT-B (`vitb_soft_pseudo.sh`), only the backbone changes.
  - **Infrastructure:**
    - `src/backbones.py` adds adapters. C-RADIO: `forward_intermediates`, taps 6/13/19/26 of 27 blocks, input in [0, 1]. Qwen ViT: our own patchify and merge-window unshuffle (equal to Qwen's processor to 6e-8), taps 5/11/17/23.
    - `train_full_ft.py --backbone cradio|qwenvit --backbone-path <dir>`. The DINOv3 path is unchanged (reproduces epoch-0 0.0160).
    - `eval_head.py` scores any head checkpoint with the training code's own evaluation.
    - Kaggle cell v2 (`kaggle_ensemble_cell_v2.py`): splits images across both T4s and handles each member's backbone kind and normalisation; `make_kaggle_bundle.py` packs adapter weights and code for offline use. Identical to v1 for V79 (192/192 rows on 48 local test images); adapter members load and run (`kaggle_local_test.py`).
    - The Mac mini (M4 Pro, MPS) is a second trainer via the `CLAUDE.md` handoff; about 1.8x slower than the PC on stage 1.
  - **Stage 1 (the gate):** frozen backbone, soft conv head, 10 epochs, holdout at epoch 10 against soft ViT-B. Tie band ~0.009 (seed sigma).

    | Backbone | c1 | c2 | c3 | c4 | Mean | vs ViT-B | Run |
    |---|---|---|---|---|---|---|---|
    | Soft ViT-B (reference) | 0.560 | 0.525 | 0.757 | 0.770 | 0.6529 | - | PC |
    | Qwen3-VL ViT 300M | 0.599 | 0.546 | 0.761 | 0.750 | 0.6640 | +0.011 | PC, 4.9 h |
    | C-RADIOv4-SO400M | 0.640 | 0.589 | 0.770 | 0.764 | 0.6907 | **+0.038** | Mac, 11.1 h; scored 0.6906 on the PC |

    Both pass. C-RADIO clearly (about 4 seed sigmas), with the gain on the small classes c1 and c2. C-RADIO seed 1 (Mac, 2026-10-29): 0.6856 (+0.033), 0.005 from seed 0, so the gain is real (two-seed mean 0.6882, +0.035); details below. The Qwen and ViT-B references have one seed each.
  - **Stage 2, C-RADIO on the PC:** LoRA r16 a32 on qkv/proj/fc1/fc2 of all 27 blocks (7.7M parameters), from the epoch-10 stage-1 head, train12k + 3,402 round-1 pseudo labels, 10 epochs.
    - **Gradient checkpointing is required:** without it the 8 GB card fills (7.9 GiB) and spills into shared system memory, more than 10x slower. With it: 0.575 s/strip, ~2.2 h per epoch, peak 3.8-5.1 GiB.
    - **Run 1 fell instead of rising:**

      | Holdout mean | ep 0 | ep 1 | ep 2 | ep 3 |
      |---|---|---|---|---|
      | C-RADIO stage 2, run 1 | 0.6906 | 0.5954 | 0.6357 | 0.6126 |
      | Soft ViT-B stage 2 | 0.6529 | 0.6435 | 0.6445 | 0.6649 |

      Training loss was above ViT-B's every epoch, and the losses were concentrated on c1/c2 (c2 0.589 -> 0.333 at epoch 1).
    - **Cause: C-RADIO changes its position embedding in training mode.** Stage 1 keeps the frozen backbone in eval mode; stage 2 calls `model.train()`. That switches C-RADIO's CPE patch generator (`vit_patch_generator.py`) to a training branch: per sample, the strip is mapped onto a random window of the 128x128 position grid (scale 0.32-1, aspect 3/4-4/3, random offset), and 10% of samples get no position embedding. Eval and Kaggle use one fixed layout: the grid resized to 100x100, strip rows in its top 16%. Even at full scale, training spreads the 16 rows over the whole grid height, so rows are 2-6x further apart than at eval. That is a systematic shift for our 1:6.25 strips, not jitter around the eval layout. Run 1 spent its epochs learning positions inference never uses, and its head (trained on eval-layout features) met a different layout at once.
    - **Measured** (`check_cradio_train_mode.py`, 4 strips, stock backbone): in training mode the tap features' cosine to the eval features is 0.77-0.97 per tap, different on every call. With the fix they are identical (max difference 0).
    - **Fix:** `RadioBackbone.train_mode_fix()` puts the patch generator back in eval mode after `model.train()`; `train_full_ft.py` calls it every epoch.
    - **Others checked:** HF DINOv3 also changes positions in training mode, but mildly: one random RoPE rescale in [0.5, 2] per batch, same for both axes, centred on eval. All earlier DINOv3 stage-2 runs had it. The Qwen ViT has no training-only behaviour (attention dropout hard-coded 0). Not affected: both stage-1 gates and all Kaggle inference (eval mode).
    - **Run 1 stopped after epoch 3** (best checkpoint, epoch 2, kept as `..._cradio_so_lora_warm_soft_pseudo01.pt`). Run 2 with the fix started 10-28 15:49 (`src/cradio_stage2_posfix.sh`, tag `_cradio_so_lora_warm_soft_posfix_pseudo01`), ~22 h.
    - **The bug was real but did not cause the drop.** Predicted: run 2's epoch 1 stays near 0.69. Got 0.5642 (c1 0.539, c2 0.255, c3 0.748, c4 0.715), below run 1's 0.5954; training loss slightly lower (0.1544 vs 0.1587). The fix stays, since it makes training match inference.
    - **Correction on the schedule:** `--gamma 0.85` is layer-wise decay and does not apply to LoRA. The LR is cosine over 10 epochs, so epochs 1-3 run at 100 / 98 / 91% of peak and epochs 8-10 at 21 / 10 / 2%. Mid-run holdout values say little about the end (soft ViT-B: 0.6366 at epoch 4, 0.7020 at epoch 10), so run 2 is judged at epoch 10 and on Kaggle. Stopping run 1 at epoch 3 was justified by the bug, not by its numbers.
    - **Open hypothesis for the drop:** LoRA at peak LR distorts C-RADIO's features much more than ViT-B's (feature distortion, as in LP-FT), hitting the small classes first. Tested on the Mac below: about a third of the epoch-1 dip is the head restart, the rest LoRA at 1e-4.
    - **Run 2 result (done 2026-10-29 14:07, ~22.3 h): the dip recovers fully and the run ends ahead of soft ViT-B.**

      | Holdout mean | ep 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
      |---|---|---|---|---|---|---|---|---|---|---|---|
      | C-RADIO run 2 | 0.6906 | 0.5642 | 0.6403 | 0.5895 | 0.6299 | 0.6704 | 0.6921 | 0.6807 | 0.6994 | 0.7039 | **0.7168** |
      | Soft ViT-B stage 2 | 0.6529 | 0.6435 | 0.6445 | 0.6649 | 0.6366 | 0.6612 | 0.6801 | 0.6781 | 0.6754 | 0.6777 | 0.7020 |

      Epoch 10 per class: C-RADIO c1 0.711 / c2 0.586 / c3 0.791 / c4 0.780 vs ViT-B 0.665 / 0.582 / 0.781 / 0.780, so +0.015 mean, almost all from c1 (+0.046), the class where C-RADIO's frozen features were stronger (E29, gate). About 1.6 seed sigmas, one seed; the gate's +0.038 shrank to +0.015 after fine-tuning, as ViT-B's frozen gain over ViT-S shrank before. Holdout cannot rank models for Kaggle, so the verdict is a rate-matched solo submission. Checkpoint: `fullft_lr0.0001_g0.85_h1024_cradio_so_lora_warm_soft_posfix_pseudo01_ep10.pt`.
  - **Mac follow-up checks (2026-10-28, `src/radio_checks.sh all`, results in `outputs/radio_layout_probe/results.json` and `outputs/lr_drift/summary.json`):**
    - **Layout: keep `top`.** Frozen probes, mean Dice (3 probe seeds): top 0.5936, native 0.5823 (-0.011, CI -0.036 to +0.007), center 0.5673 (-0.026, CI -0.039 to -0.017), stretch 0.5479 (-0.046, CI -0.077 to -0.008). No layout beats top by 0.01 with a CI above 0, so no new stage-1 head is needed. Center loses c2 (0.455 vs 0.550); apart from c2 it is level with top.
    - **Drift: C-RADIO's feature movement scales with LR.** 1 epoch (300 steps, 1,200 strips) at constant peak LR from the stage-1 head; mean relative change of the tap features from stock, and holdout:

      | LR | Feature drift (rel, mean of taps) | Holdout ep 0 -> 1 | Drop |
      |---|---|---|---|
      | 1e-4 | 0.200 | 0.6907 -> 0.6585 | -0.032 |
      | 3e-5 | 0.072 | 0.6907 -> 0.6763 | -0.014 |
      | 1e-5 | 0.029 | 0.6907 -> 0.6756 | -0.015 |

    - **Reading it:** 1e-4 moves the features ~7x more than 1e-5 and loses most; 3e-5 and 1e-5 tie (differences below the 0.009 seed sigma). A small drop remains even at 1e-5, so drift is not the whole story. The hypothesis was C-RADIO vs ViT-B at the same LR; the **ViT-B reference arm was not run** (head and gated weights absent on the Mac), so that comparison is still open. The short runs also did not reproduce the PC's c2 collapse (c2 0.58-0.61 here vs 0.255 in a full epoch at 1e-4): 300 steps has limited power. Candidate for a stage-2 rerun: C-RADIO LoRA at 3e-5 or lower. Single seed.
    - **Corrected reading (supersedes the earlier "Caveats (PC review)" note, whose head/backbone split the head-only control below refutes):** the 300-step proxy's holdout drops are dominated by the head/optimizer restart transient and do not predict stage 2 (ViT-B -0.097 in the proxy vs -0.009 in its real stage-2 epoch 1; C-RADIO -0.032 vs about -0.13). Only the drift ratio survives: LoRA moves C-RADIO's features 1.7x more than ViT-B's at 1e-4, and the LR that matches ViT-B's drift is about 5.5e-5. Still true from the earlier note: judge run 2 at epoch 10 and on Kaggle, and a lower LR may not finish higher (on ViT-S, 1e-4 dipped early and still beat 5e-5 at the end, B7).
    - **Head-only control and ViT-B reference arm (Mac, 2026-10-28 23:04-23:26; `summary.json` now has the ViT-B arm):**

      | Arm (300 steps, 1,200 strips) | Feature drift (rel) | Holdout ep 0 -> 1 | Drop |
      |---|---|---|---|
      | C-RADIO, head only (frozen backbone) | 0 | 0.6907 -> 0.6527 | -0.038 (c1 0.640 -> 0.485) |
      | C-RADIO LoRA 1e-4 | 0.200 | 0.6907 -> 0.6585 | -0.032 |
      | C-RADIO LoRA 3e-5 / 1e-5 | 0.072 / 0.029 | -> 0.6763 / 0.6756 | -0.014 / -0.015 |
      | ViT-B LoRA 1e-4 | 0.120 | 0.6513 -> 0.5546 | -0.097 (c4 0.77 -> 0.55) |

    - **Hypothesis, first half holds:** at the same LR, LoRA moves C-RADIO's features 1.7x more than ViT-B's (0.200 vs 0.120). The C-RADIO LR with ViT-B@1e-4's drift is 5.5e-5.
    - **But the dip does not follow the drift, and the PC's split is not supported.** The head alone costs -0.038, more than the whole 1e-4 LoRA drop, so most of the early dip is the head restarting (stage-1 head at the end of its cosine, back to peak 3e-4 with fresh AdamW moments), mainly on c1. Untested: a head-only warm-up before LoRA, or a lower `--head-lr`.
    - **The 300-step arm is not a proxy for stage 2:** ViT-B drops -0.097 here yet only -0.009 in its real stage-2 epoch 1, and C-RADIO drops -0.032 here against about -0.13 on the PC. So 5.5e-5 is a drift-matching LR, not a validated one; it should not replace run 2's LR on this evidence. ViT-B's epoch 0 scored 0.6513 on the Mac against 0.6529 recorded (MPS bf16). Single seed, one subset.
    - **Pre-registered 2026-10-28 (Mac), two runs, in this order. (a) Full-epoch head-only control**, `train_full_ft.py` as the PC's run 2 epoch 1 (C-RADIO, stage-1 epoch-10 head, train12k + 3,402 round-1 pseudo labels, soft targets, blackout, bs 4, seed 0, constant peak LR over the one epoch) with `--freeze-backbone` instead of LoRA, tag `_cradio_headonly_fullep1`. Compared with run 2 epoch 1 (0.5642: c1 0.539, c2 0.255, c3 0.748, c4 0.715) and epoch 0 (0.6906). **Rule:** head-only epoch-1 mean <= 0.60 = the head/optimizer restart explains most of the stage-2 dip; >= 0.66 = the dip comes from LoRA moving the backbone; in between = mixed. **(b) Seed-1 stage-1 gate** (`cradio_so_stage1.sh full 1`, after (a)). **Rule:** epoch-10 holdout mean >= 0.6529 = the +0.038 is real; 0.6439 to 0.6529 = marginal, report both seeds; < 0.6439 = mostly seed luck, and the PC's stage 2 should not be continued on the strength of the gate. Reported against seed 0 (0.6907) and ViT-B (0.6529). **Result (a), 2026-10-29 (5,057 s):** head-only epoch 1 = **0.6461** (c1 0.598, c2 0.528, c3 0.735, c4 0.725) vs epoch 0 0.6907 and run 2 epoch 1 0.5642 (c1 0.539, c2 0.255, c3 0.748, c4 0.715). That is between the rule's 0.60 and 0.66, so **mixed**: the head restart alone costs -0.045, about a third of the PC's -0.126; the other -0.082 is LoRA at 1e-4, concentrated on c2 (0.528 vs 0.255) and c1 (0.598 vs 0.539). c3 and c4 are no worse with LoRA. Caveats: single seed; c2 has about 11 positives in the holdout, so it is noisy; PC run on CUDA with gradient checkpointing. **Result (b), seed 1 (2026-10-29, 11 h): epoch-10 holdout mean 0.6856** (c1 0.614, c2 0.597, c3 0.768, c4 0.763), also its best epoch. Against seed 0 (0.6907) that is -0.005, inside the 0.009 seed sigma; against soft ViT-B (0.6529) it is +0.033. Rule: >= 0.6529, so the gate gain is real (two-seed mean 0.6882, +0.035). The PC's stage 2 is not undermined by the gate. Two seeds for C-RADIO, one for the ViT-B reference.
  - **Kaggle preparation (2026-10-29), all passed:** the Mac-merged device code reproduces soft ViT-B's 0.6529 exactly; C-RADIO in fp16 (T4s have no bf16) scores 0.7165 vs bf16 0.7163 on holdout, no overflow; bundle `outputs/kaggle_bundle_cradio/` (878 MB); rate-matched solo thresholds on all 5,506 test images PIX [0.45, 0.38, 0.48, 0.18], min area [1050, 2450, 1750, 5250] (`cradio_rate_match.py`; the soft ViT-B solo at its own PIX reproduces the same rates); the v2 cell's 192 decisions on 48 local test images match the rate-match pass exactly; C-RADIO costs 3.5x the soft ViT-B per image, so ~25-30 min on two T4s. c4 caveat: its rate curve is nearly flat (0.45 -> 0.18 adds ~9 of 5,506 images while masks grow ~8%), worth about +-0.0003. Ready cell: `src/kaggle_cell_cradio_solo.py`.
  - **Kaggle result (2026-10-29): 0.90766 private / 0.91947 public, the new best single model**, +0.00071 / +0.00065 over the soft ViT-B solo (0.90695 / 0.91882), both splits up. 19.8 min on two T4s; predicted-positive rate 11.47%, as rate-matched, so the gain is in which pairs and pixels fire, not how many. The holdout gain (+0.015) shrank to +0.0007 on Kaggle, as backbone gains have before (ViT-S -> ViT-B: +0.020 frozen -> +0.0036). One seed; still 0.0011 below V79 (0.90874).
  - **Was next:** Kaggle solo submission of run 2 (epoch 10) against 0.90695, after four local checks: the merged device code reproduces soft ViT-B's 0.6529, C-RADIO in fp16 (T4s have no bf16) matches bf16, thresholds rate-matched on the test set, and the v2 cell's runtime fits Kaggle's 60 minutes (estimate ~40 min on two T4s). Then Qwen stage 2. An optional later test: whether avoiding the early dip (head warm-up, lower `--head-lr`, or LoRA at ~5.5e-5) ends higher; it needs full-length runs, since the 300-step proxy misled.

- **E32, C-RADIO in the ensemble (2026-10-30).** `ensemble_maps.py` saved each member's 3-view test probabilities once (V79's five + C-RADIO, 50 min), so every candidate set was rate-matched to V79's firing rates from disk; V79 rebuilt from the maps reproduced E26's record exactly. **V79 + C-RADIO: 0.90911 private / 0.91813 public**, +0.00037 / +0.00246 over V79 and 0.00028 above 1st place's private 0.90883 (within noise; ~75 submissions judged on private carry selection luck). About 42 min on two T4s. It contradicts the E21-based prediction that a second student of the round-1 teacher would hurt: C-RADIO helped despite sharing the teacher's labels. Qwen (stage 2 holdout 0.6974, a tie with soft ViT-B) was also mapped: rate-matched alone, C-RADIO and Qwen are the most similar pair of all 21 (1.52% of test pairs differ; the three pseudo-label students are the most alike trio), and Qwen costs ~18 min on Kaggle (pure-inference timing: 0.90x C-RADIO), so V79 + C-RADIO + Qwen (~60 min) does not fit.
  - **Swap, pseudo-label ViT-B -> C-RADIO (5 members, ~36 min): 0.90853 private / 0.91718 public**, below the 6-member on both splits (-0.00058 / -0.00095) and split-mixed against V79 (-0.00021 / +0.00151), as the soft-ViT-B swap into the same slot was (-0.00041 / +0.00056). So the pseudo-label ViT-B still contributes beside C-RADIO, swapping the student slot is undetectable, and adding a member is what helped. Read with E21: what hurt there was losing teacher-trained members; here all four stay. The lora_r8 swap and V79 + Qwen cells are ready, unsubmitted.

- **E33, DINOv3 ViT-H+ stage-1 gate (2026-10-29/30, Mac).** C-RADIO's Kaggle solo (0.90766) became the best single; does a bigger encoder beat it? DINOv3 ViT-H+ (840M, 32 blocks x 1280, Meta's official 7B distill, best presence AUC in E29: 0.965) got the frozen stage-1 gate only (`src/vith_stage1.sh`, soft recipe, taps (7, 15, 23, 31), 21.4 h at ~7,580 s per epoch on MPS).
  - **Pre-registered rule** (epoch-10 holdout mean vs C-RADIO's two-seed gate mean 0.688): >= 0.697 clearly better, stage 2 worth considering; 0.679-0.697 tie, not worth a 40-50 h stage 2; < 0.679 stop.
  - **Result: epoch 10 = 0.6660** (c1 0.603, c2 0.540, c3 0.761, c4 0.761); best 0.6729 at epoch 8. **Below 0.679: stop.**

    | Frozen backbone, stage 1 | c1 | c2 | c3 | c4 | Mean |
    |---|---|---|---|---|---|
    | Soft ViT-B | 0.560 | 0.525 | 0.757 | 0.770 | 0.6529 |
    | Qwen3-VL ViT 300M | 0.599 | 0.546 | 0.761 | 0.750 | 0.6640 |
    | **DINOv3 ViT-H+** | 0.603 | 0.540 | 0.761 | 0.761 | **0.6660** |
    | C-RADIO-SO400M, seed 0 / seed 1 | 0.640 / 0.614 | 0.589 / 0.597 | 0.770 / 0.768 | 0.764 / 0.763 | 0.6907 / 0.6856 |

  - **Reading it:** ViT-H+ is +0.013 over ViT-B (about 1.5 seed sigmas), level with the Qwen ViT, and 0.022 below C-RADIO; the small classes are where it falls short (c1 0.603 vs 0.614-0.640, c2 0.540 vs 0.589-0.597). More parameters within the DINOv3 family did not close the gap that C-RADIO's multi-teacher distillation opened. One seed; holdout cannot rank models for Kaggle. Checkpoints (3.4-3.5 GB each, stock backbone included) are in `outputs/checkpoints`.

- **E34, C-RADIO stage 2 without pseudo labels (2026-10-31).** E32 found the three round-1 pseudo-label students the most alike trio on the test set and the student slot interchangeable on Kaggle, so: is a C-RADIO trained only on the real labels a better 6th member? `src/cradio_stage2_nopseudo.sh` is E31 run 2 minus `--pseudo-ids` (train12k only, 12,068 strips, 17.5 h).
  - **Holdout: epoch 10 = 0.7341** vs run 2's 0.7168, but almost all of it is c2 (0.672 vs 0.586, the rarest class); c1 -0.006, c3 +0.001, c4 -0.013. A tie. Same early dip (0.69 -> 0.56 at epoch 1) and recovery.
  - **Diversity, rate-matched alone to V79's test rates: passes.** It disagrees with the pseudo ViT-B on 2.47% of test pairs (pseudo C-RADIO 1.83%), with V79 on [2.07, 0.42, 6.19, 0.24]% per class (pseudo C-RADIO [1.45, 0.40, 5.05, 0.18]%, as independent as the original vitb and lora_r8), and with the pseudo C-RADIO on 1.83%. The students' similarity came from the shared teacher labels, not the backbones. Independent is necessary, not sufficient: its accuracy on Kaggle is unmeasured.
  - **Ready:** `src/kaggle_cell_ens6_add_cradio_np.py` (V79 + this model, rate-matched PIX [0.66, 0.59, 0.63, 0.55], min area unchanged, ~42 min), compare against 0.90911. Bundle `outputs/kaggle_bundle_cradio_np/` (only the .pt needs uploading). On 48 local test images the cell's 192 decisions match the rate-match pass exactly.
  - **Kaggle: 0.90886 private / 0.91717 public**, below the pseudo C-RADIO in the same slot on both splits (-0.00025 / -0.00096), near noise. More independent but not better: what the pseudo labels buy outweighed the diversity they cost. The holdout went the other way (0.7341 vs 0.7168), which points to test-distribution exposure and teacher distillation rather than plain data quantity; the three are confounded here. Best stays 0.90911.
  - **Why pseudo labels help: mostly the teacher's labels, not quantity or test exposure alone** (corrected the same day: a first reading of "test-distribution exposure" ignored E22). Existing solo pairs: ViT-S + 4,032 self-labelled test images (exposure and more images, no better teacher) +0.0006 private / +0.0029 public; ViT-S + 3,402 teacher-labelled +0.0032 / +0.0048; ViT-B +0.0018 / +0.0022; ViT-S BCE +0.0052 / +0.0034. The gain is the ensemble's answers distilled onto the scored images, which also explains why the holdout does not see it (E35's hybrid corrects this: about two-thirds of the gain is on test images the student never trained on). Self-labels add no information, so E22 measures label quality; for quantity of correctly labelled data the nearest point is 8.8k -> 12k real images (+37%) = +0.0006 private (early recipe), against +0.0018 to +0.0052 for +3.4k teacher-labelled test images: suggestive that well-labelled test-distribution images are worth several times as many train ones. Unmeasured: a quantity-matched run, teacher labels on training images only. **E35 reverses this reading:** E22's self-labelled model over-fires at the fixed rule; at matched firing rates it recovers most of the gain, so it is mostly test exposure.
  - **No-pseudo C-RADIO solo: 0.90332 private / 0.91734 public**, -0.0043 / -0.0021 below the pseudo C-RADIO solo (0.90766 / 0.91947), although the holdout ranked it above (0.7341 vs 0.7168). Every student's gain is bounded by its gap to the teacher (0.90756): ViT-B closes 55% of 0.0033, ViT-S 46% and 77% of ~0.0068, C-RADIO ~100% of 0.0042. The +0.0043 solo value shrinks to +0.00025 inside the 6-member: the other members are the teacher, so its knowledge is already in the vote.
- **E35, what the pseudo-label gain is built on: a 2x2 on ViT-S (2026-11-01/02).** Score optimisation is parked; this is a measurement. Recipe of `vits_lora_r16` (C, 0.90063) and its round-1 pseudo student (D, 0.90380) exactly: LoRA r16 all-6, the same stage-1 head (holdout 0.7135, now in `checkpoints/_backup/`), blackout, hard targets, 10 epochs, epoch-10 snapshot. Rows: 8,666 or 12,068 real train images; columns: without or with the 3,402 teacher-labelled test images. New runs (`src/attribution_2x2.sh`, 7.9 h): **A** 8,666 real; **B** 8,666 real + 3,402 teacher test = 12,068 (C's count); **C'** C with seed 1, the Kaggle seed noise never measured before. The 8,666 are a stratified random subset of train12k by defect-class signature (`make_subset_split.py`, `train8666_ids.csv`); class mix and class weights match train12k.
  - **Holdout, epoch 10:** A 0.6890, B 0.6789, C' 0.6799, against C 0.6911 and D 0.6895. The seed alone moves it 0.0112 (C vs C'), more than the whole A-D spread, so the holdout cannot see any of these effects.
  - **Ready:** bundle `outputs/kaggle_bundle_attr/` (3 x 125 MB) and cells `src/kaggle_cell_attr_{sub8666,sub8666_pseudo01,seed1}_solo.py` (v2 cell, one member, the ViT-S solo config PIX [.60, .60, .60, .45], min area [1050, 2450, 1750, 5250], the fixed rule C, D and self were scored at). All three run on 48 local test images (26-28 non-empty of 192 rows; C in the same cell 30).
  - **Readings, stated before Kaggle:** n = |C' - C| is the noise floor; Q = C - A is +3,402 real train images; T = B - A is +3,402 teacher-labelled test images at the same count; B - C is test images replacing train images; D - B against Q (and D - C against T) tells whether the two add up or overlap; D - self (+0.0026, exists) is label quality at fixed exposure.
  - **Kaggle (private / public):** A 0.90192 / 0.91057, B 0.90477 / 0.91517, C' 0.89911 / 0.91094; existing C 0.90063 / 0.90913, D 0.90380 / 0.91397.
  - **Noise:** C' - C = -0.00152 / +0.00181, opposite signs from the seed alone. Single-run sigma about 0.0011 / 0.0013, from one replicate, so rough.
  - **Teacher-labelled test images: +0.0030 / +0.0047**, about the same on both bases (B - A +0.00285 / +0.00460; D - C +0.00317 / +0.00484), 2.8 and 3.7 sigma.
  - **Real train images, +39%: no measurable gain** (C - A -0.00129 / -0.00144; D - B -0.00097 / -0.00120; about 1 sigma, sign down). The two kinds of data do not overlap visibly ((D - C) - (B - A) = +0.0003 / +0.0002).
  - **At the fixed rule (superseded below):** the self-labelled model is +0.0006 / +0.0029 over C and D is +0.0026 / +0.0019 over it. That read as "the labels carry it", but the self-labelled model over-fires.
  - **Scope:** a ViT-S LoRA with 1.33M trainable parameters, one seed replicate, one fixed decision rule. Not evidence on how larger or fully trained models respond to data. B is last on holdout and first on Kaggle of the five.
  - **Rereads:** E23's "longer head" hint (-0.00151) is seed noise: C' with the 30-epoch head matches the 10-epoch control (0.89911 / 0.89912). E12's LoRA over full fine-tune (+0.00103) and E31's C-RADIO over soft ViT-B (+0.00071) are below this noise, if it holds for those backbones.
  - **Firing rates are not the explanation for the teacher-label gain.** `attribution_rates.py` ran the real cell on all 5,506 test images locally. Predicted positive: A 11.14%, B 11.30%, C 11.60%, C' 11.31%, D 11.54%, self 12.17%. Teacher labels move it +0.16 (B - A) and -0.06 (D - C) points, less than a reseed (0.29). More real images fire +0.35 points more, about 77 pairs at the fixed rule, which could account for most of the -0.0011 (rough estimate; a false alarm costs 0.000045): read that effect as zero, not as harm.
  - **Where decisions differ:** on the 13,608 pairs the pseudo students saw, A~B differ on 32, C~D on 17, a reseed on 25; on the other 8,416, on 321, 343 and 310. So a teacher-labelled student's decisions differ about as much as a reseed's. Teacher-labelled students draw smaller c3 masks in both pairs (B/A -4.3%, D/C -4.7%, on seen and unseen; reseed +1.5%, self +2.3%); nothing yet shows this is what scores.
  - **Hybrid setup:** `src/kaggle_cell_attr_hybrid.py` scores each image with one model, B on the 3,402 it saw and A on the other 2,104. The metric is additive over pairs, so H - A is the gain on seen images and B - H the gain on unseen ones. A full local run matches the merged solos on 22,024 of 22,024 rows. Unseen images are the ones the teacher's members disagreed on, the hard ones, and hold most of the seed noise. Teacher labels on train images are not a clean control: the teacher's members trained on those images.
  - **Hybrid: 0.90285 / 0.91229. About two-thirds of the gain is on images the student never trained on.** H - A (seen) +0.00093 / +0.00172, 33% / 37%; B - H (unseen) +0.00192 / +0.00288, 67% / 63%; per image, unseen images gain about 3x as much. So teacher labels mainly make a better model on the test distribution; repeating the teacher on seen images is the smaller part. One pair: B - H is 1.3x / 1.6x the reseed noise; private and public agree on the split.
  - **Exposure against label quality, at matched firing rates: 0.90318 / 0.91187, mostly exposure.** The self-labelled model fires 12.17% against C's 11.60%, almost all class 3 on images outside the teacher's set. Rate-matched to C (`src/kaggle_cell_attr_self_matched.py`, PIX [0.59, 0.67, 0.79, 0.49], 11.61%), it is +0.00255 / +0.00274 over C, 80% / 57% of D - C and 1.7x / 1.5x the noise. The teacher's labels add +0.00062 (a tie) / +0.0021 (about 1 noise). The same weights at the two rules differ +0.00195 / -0.0002, no seed noise involved. So at the fixed rule over-firing hid the exposure gain, and E22 and E34's "mostly the teacher's labels" was wrong. What the teacher still gives: no inflated confidence, so its students need no rate-matching (D 0.90380 at the fixed rule, self 0.90123).
  - **Unmeasured: mask size.** Class 3 needed PIX 0.60 -> 0.79, which also thins its masks (mean area 18,083 -> 16,731; C 17,681, D 16,845). So D - S' is matched on rate and mask size, but S' - C is not, and part of the gain over C may be thinner c3 masks, which C could also get from a threshold change. C with c3 masks thinned to the same size at the same rate would test it, with no seed noise.

**Not yet run:** ideas with their reasoning and cheapest tests are in `ideas_backlog.md`; open continued-pretraining hypotheses are in `continued_pretraining.md`.

## Methodology lessons

1. **Holdout cannot rank models for Kaggle.** Across 8 models, holdout and private score are uncorrelated (r = -0.12, E12), and the ordering has inverted repeatedly. Use holdout for *mechanism* checks (mask size, overshoot), not selection.
2. **Holdout also biases decision rules toward firing.** It has ~0.9% false-alarm pairs against ~9% on the test set, so a holdout-tuned threshold always says "fire more" (E21).
3. **Noise floor.** Seed sigma is about 0.009 on holdout. On Kaggle, a ViT-S solo reseeded moved -0.0015 private / +0.0018 public (E35, one replicate), so single-run solo differences below about 0.0015 are ties, and private and public moving in opposite directions is the usual sign of no real change.
4. **Compare at matched firing rates.** Any change to model, loss or ensemble shifts the probability scale. Rate-match thresholds on the test set, label-free (`*_rate_match.py`), before comparing. E22's self-labelled control, compared at a fixed rule, hid most of the exposure gain until E35 rate-matched it.
5. **Verify the mechanism, then let Kaggle decide.** E24 -> E25 -> E26 is the template: measure where the loss is, change the cause, check the mechanism moved, then submit.
6. **Position geometry is a recurring trap.** Our strips are 1:6.25, and every place a model's position encoding is built for the input (E20 crops, E27 continued pretraining, E31 C-RADIO's training branch) has bitten. Before fine-tuning a new backbone, grep its code for `self.training` branches: `model.train()` can change the inputs, not just dropout.
7. **Operational lessons:**
   - Bundling must keep `loss` and `head_arch`; two silent bugs came from dropped keys.
   - Never resume from a snapshot without optimizer state, or a merged LoRA checkpoint.
   - Background jobs here are capped at 30 minutes, so long runs are launched detached (`nohup`) and watched through their logs.
   - After a wrapper is killed, check for surviving launchers before restarting anything: a duplicate stage once started this way.
   - Never edit a shell script while bash is running it (bash reads scripts as it goes); copy it instead.
   - The PC has 16 GB RAM with 1-3 GB free: a local test holding 6 models crashed a running gate (E31). Nothing memory-heavy next to a long job.

## Key scripts (`src/`)

| Script | Purpose |
|---|---|
| `train_full_ft.py` | Training. Main flags: `--backbone dinov3\|cradio\|qwenvit`, `--backbone-path`, `--model-id`, `--lora-r/--lora-alpha/--lora-targets`, `--grad-checkpoint`, `--freeze-backbone`, `--init-head`, `--backbone-ckpt`, `--head-arch conv\|progressive\|simplex`, `--target any\|soft`, `--loss ce_dice\|bce_dice\|lovasz\|metric`, `--weight-power`, `--pseudo-ids`, `--pseudo-mask-dir`, `--augment --aug-strength blackout` |
| `make_kaggle_bundle.py`, `kaggle_ensemble_cell.py` | Kaggle packaging and the submission cell |
| `pseudo_teacher.py`, `build_pseudo_labels.py`, `self_teacher.py` | Pseudo labels from an ensemble, or from a member's own TTA views |
| `*_rate_match.py`, `soft_member_match.py` | Label-free threshold matching on the test set |
| `boundary_diag.py`, `component_diag.py`, `ensemble_mask_check.py`, `mask_agreement.py` | Where the score is lost: mask size, overshoot, agreement |
| `context_diag.py`, `pseudo_diag.py` | Context use; ensemble similarity and threshold fit |
| `cpt_dino.py`, `cpt_mech_diag.py` | Continued pretraining (E27) and its mechanism diagnosis |
| `vlm_*.py` | Zero-shot VLM arms (E28) |
| `encoder_probe.py`, `encoder_compare.py`, `encoder_test_compare.py` | Frozen-encoder probes and complementarity (E29) |
| `shift_analysis.py`, `shift_followups.py` | Train-test shift and test-like validation (E30) |
| `backbones.py`, `eval_head.py`, `check_cradio_train_mode.py` | Non-DINOv3 backbone adapters, head scoring, the C-RADIO train-mode check (E31) |
| `kaggle_ensemble_cell_v2.py`, `kaggle_local_test.py` | Two-GPU, multi-backbone submission cell and its local dry run |
| `vitb_warm.sh`, `vitb_pseudo.sh`, `calib_ab.sh`, `vitb_soft_pseudo.sh`, `qwen_gate.sh`, `cradio_stage2_posfix.sh`, ... | Launchers that reproduce each experiment exactly |
