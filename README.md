# MD²Net — Task-driven enhancement and Wasserstein box regression for benthic debris detection

Reference implementation and reproduction scripts for the manuscript
*MD²Net: Task-driven enhancement and Wasserstein box regression for benthic debris detection*
(submitted to **Ecological Informatics**, manuscript ECOINF-D-26-04401).

This repository is the companion to the revise-and-resubmit. It contains every
component needed to reproduce the reported tables and figures, in response to
the editor's reproducibility requirement and to
Huettmann & Arhonditsis (2023), *Ecological Informatics* 76, 102132
(https://doi.org/10.1016/j.ecoinf.2023.102132).

---

## 1. What is where

| File / directory | Role |
|---|---|
| `uem.py` | Gated residual underwater enhancement module (UEM), Eqs. (5)–(14). 131 trainable parameters. Standalone import: `from uem import UEM`. |
| `rfahead.py` | Receptive-field attention head, Eqs. (15)–(17). Extracted verbatim from the original repository's `RFAHead.py`. |
| `nwd_loss.py` | Normalised Wasserstein Distance and the 0.3·CIoU + 0.7·NWD mixed box loss, Eqs. (18)–(23), plus the NWD scale-constant helper. |
| `block.py`, `metrics.py` | Vendored Ultralytics modules kept so that `rfahead.py`, `UEM` and the box loss can be dropped into a YOLOv13n trainer. `block.py` contains `UnderwaterEnhance` (line ~1925) and `metrics.py` contains `wasserstein_loss` (line ~18). |
| `configs/` | `trash_icra19.yaml`, `cou.yaml` — dataset paths, class names, splits. |
| `data/make_splits.py` | Deterministic train/val/test split generation (fixed seed, stable sort). |
| `train.py` | Configurable training entry point for all eight Table-4 configurations and the mixing-weight sweep. |
| `diagnostics/` | `mixing_weight_sweep.py`, `paired_feature_analysis.py`, `count_bias_sweep.py`, `cou_quality_stratified.py`. |
| `original/` | The exact files that were in the repository at first submission (kept for provenance). |

---

## 2. Environment

Tested configuration used for the reported experiments:

- Ubuntu 22.04 LTS, Python 3.12, PyTorch 2.3.0, CUDA 12.1
- Ultralytics 8.3.63 (YOLOv13n)
- NVIDIA GeForce RTX 3090 (24 GB), AMD EPYC 7642, 90 GB RAM

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics==8.3.63 einops numpy pandas matplotlib
```

---

## 3. Data

Trash-ICRA19 and COU are distributed by the Interactive Robotics and Vision
Laboratory, University of Minnesota:

- Trash-ICRA19 — https://irvlab.cs.umn.edu/resources/trash-icra19
- COU — https://irvlab.cs.umn.edu/resources/cou-common-objects-underwater

The dataset licences do not permit us to redistribute the images, so we ship
deterministic split-generation scripts and access links instead.

```bash
# Trash-ICRA19 (train/val/test = 5,720 / 820 / 1,144 images)
python data/make_splits.py --dataset trash --root ../datasets/Trash-ICRA19 \
    --out splits/trash_icra19 --seed 0

# COU
python data/make_splits.py --dataset cou --root ../datasets/COU \
    --out splits/cou --seed 0
```

---

## 4. Reproduce the reported tables

### 4.1 Table 2 — detector comparison on Trash-ICRA19 validation

```bash
for m in yolov5n yolov8n yolov10n yolov12n yolov13n rt-detr-l; do
  python train.py --data configs/trash_icra19.yaml --variant baseline \
      --seed 0 --name table2_$m --project runs/table2
done
```

### 4.2 Table 4 — eight component ablations

```bash
for v in baseline uem rfhead nwd uem_rfhead uem_nwd rfhead_nwd full; do
  python train.py --data configs/trash_icra19.yaml --variant $v \
      --seed 0 --name table4_$v --project runs/table4
done
```

### 4.3 Table 4c — three-seed repeat (RFAHead vs full)

```bash
for s in 0 1 2; do
  python train.py --data configs/trash_icra19.yaml --variant rfhead --seed $s \
      --name table4c_rfhead_s$s --project runs/table4c
  python train.py --data configs/trash_icra19.yaml --variant full --seed $s \
      --name table4c_full_s$s --project runs/table4c
done
```

### 4.4 Table 4d — parameter-matched head comparison

See `configs/` for the matched conventional head (two stride-1 3×3 convs at
widths 56/112/200; 1.677 M head parameters, 32-parameter difference before fusion).

### 4.5 Tables 3 and S2 — supervised COU evaluation

```bash
python train.py --data configs/cou.yaml --variant baseline --seed 0 \
    --name table3_yolov13n --project runs/cou
python train.py --data configs/cou.yaml --variant full --seed 0 \
    --name table3_md2net --project runs/cou
```

### 4.6 Table 5 — analytic residual bound

```bash
python -c "from uem import initial_residual_report as r; print(r())"
```

### 4.7 Tables 6 and 7 / Figures S1 and 6

```bash
python diagnostics/paired_feature_analysis.py --weights runs/table4/full/weights/best.pt \
    --data configs/trash_icra19.yaml --out results/paired_attention.json
python diagnostics/count_bias_sweep.py --preds runs/table4/full/predictions.json \
    --out results/count_bias_sweep.csv
```

---

## 5. Additional analyses supplied in the revision

These scripts implement the checks requested by the reviewers and the
pre-submission expert review. Run them on the same workstation and insert the
real outputs into the manuscript; the repository does **not** ship fabricated
numbers for them.

```bash
# Reviewer 1, comment 4 / Section 4.3.2: mixing-weight sweep
python diagnostics/mixing_weight_sweep.py --data configs/trash_icra19.yaml \
    --seeds 0 1 2 --out results/mixing_weight_sweep.csv

# Reviewer 1, comment 1 & Reviewer 2, comment 1: direct attention/gradient diagnostic
python diagnostics/paired_feature_analysis.py --weights <best.pt> \
    --data configs/trash_icra19.yaml --out results/paired_attention.json

# Reviewer 2, comment 5: COU robustness by image-quality proxy (no turbidity labels)
python diagnostics/cou_quality_stratified.py --preds <preds.json> \
    --images ../datasets/COU/images --out results/cou_quality_stratified.csv

# Section 5.5: count bias across operating points
python diagnostics/count_bias_sweep.py --preds <preds.json> \
    --out results/count_bias_sweep.csv
```

---

## 6. Method integration notes

`train.py` is a documented integration template: it resolves the requested
variant into three boolean/continuous switches (use UEM, use RFAHead, NWD
weight), seeds PyTorch/CUDA, and defines the exact wiring point where the three
modules are inserted into the YOLOv13n trainer. The remaining integration is
mechanical:

1. Build YOLOv13n from the vendored Ultralytics source.
2. If UEM is requested, prepend `uem.UEM()` to the model's input path.
3. If RFAHead is requested, replace the `Detect` head at P3/P4/P5 with
   `rfahead.RFAHead`.
4. Set the box loss to `nwd_loss.MixedBoxLoss(ciou_weight, nwd_weight, C)`.
5. Train with AMP, batch 16, 640×640, cosine off, lr 0.01, weight decay 5e-4,
   patience 100, max 200 epochs; select the checkpoint by validation mAP50–95.
6. Write validation metrics to `<project>/<name>/metrics.csv`.

---

## 7. Citation

If you use this code, please cite the manuscript and the reproducibility
policy paper:

```
Hu, Z., Cheng, Y., Zhou, J., Zhao, L. MD²Net: Task-driven enhancement and
Wasserstein box regression for benthic debris detection. Ecological Informatics
(submitted).

Huettmann, F., Arhonditsis, G., 2023. Towards an ecological informatics
scholarship that is reflective, repeatable, transparent, and sharable!
Ecological Informatics 76, 102132. doi:10.1016/j.ecoinf.2023.102132
```

## Licence

The vendored Ultralytics modules (`block.py`, `metrics.py`, `rfahead.py`) retain
their AGPL-3.0 licence. The MD²Net-specific additions (`uem.py`, `nwd_loss.py`,
diagnostics and scripts) are released under the same AGPL-3.0 terms for
consistency.
