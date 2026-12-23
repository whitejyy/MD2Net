# MD²Net

**Task-driven enhancement and Wasserstein box regression for benthic debris detection**

MD²Net builds on YOLOv13n to detect debris in seabed images. It learns image corrections jointly with the detector, applies receptive-field attention at multiple scales, and combines CIoU with normalized Wasserstein distance (NWD) for box regression.

[Source files](#source-files) · [Results](#results) · [Datasets](#datasets) · [Experimental setup](#experimental-setup) · [Training and validation](#training-and-validation) · [Diagnostics](#diagnostics) · [Citation](#citation)

## Source files

| File | Role |
| :--- | :--- |
| [block.py](./block.py) | `UnderwaterEnhance` implements the underwater enhancement module (UEM). Its 131 trainable parameters control colour, edge and brightness adjustments through a residual connection. |
| [RFAHead.py](./RFAHead.py) | `RFAHead` applies two successive `RFAConv` blocks at each feature scale before predicting classes and boxes. |
| [metrics.py](./metrics.py) | `wasserstein_loss` takes paired boxes in `(x_min, y_min, x_max, y_max)` format and returns a similarity score. The NWD penalty is one minus this score. |
| [train.py](./train.py) | Builds a detector from a local YOLOv13n model YAML and calls `model.train()`. |
| [val.py](./val.py) | Loads a trained checkpoint and calls `model.val()` on the selected dataset. |
| [data.yaml](./data.yaml) and [COU.yaml](./COU.yaml) | Define split paths and class order for Trash-ICRA19 and COU, respectively. |
| [requirements.txt](./requirements.txt) | Lists package versions and a platform-specific FlashAttention wheel. |
| [results.zip](./results.zip) | Contains the CSV tables for the loss-weight analysis, a peak-metric summary and per-epoch records. |
| [diagnostics.zip](./diagnostics.zip) | Contains four scripts for count bias, COU image quality, paired feature analysis and loss-weight sweeps. |

## Results

Tables 2 and 3 of the manuscript report the following scores (%). Each detector was trained separately on each dataset. The Trash-ICRA19 comparison uses seed 0.

| Dataset | Detector | Precision | Recall | mAP50 | mAP50–95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Trash-ICRA19 | YOLOv13n | 48.9 | 40.3 | 45.0 | 28.1 |
| Trash-ICRA19 | **MD²Net** | **49.9** | **46.6** | **48.6** | **32.3** |
| COU | YOLOv13n | 89.5 | 83.2 | 88.4 | 77.2 |
| COU | **MD²Net** | **91.9** | **85.7** | **89.6** | **78.2** |

MD²Net exceeded YOLOv13n by **4.2 percentage points on Trash-ICRA19** and **1.0 percentage point on COU** in mAP50–95. This metric averages AP over IoU thresholds from 0.50 to 0.95 in steps of 0.05.

### Reading the loss-weight results

To inspect Tables 4e and 4f without training a model, clone the repository and extract the results archive.

```bash
git clone https://github.com/whitejyy/MD2Net.git
cd MD2Net
python -m zipfile -e results.zip .
```

| Extracted file | Contents |
| :--- | :--- |
| `results/manuscript/table_4e.csv` | Seed 0 precision, recall, mAP50, mAP75 and mAP50–95 for each loss mixture. |
| `results/manuscript/table_4f.csv` | mAP50–95 for seeds 0, 1 and 2, the mean (%) and the sample standard deviation (percentage points). |
| `results/peaks.csv` | Peak epoch, scores on a 0 to 1 scale and the path to each listed run’s `results.csv`. |

In both tables, `rfhead` uses the original RGB input and `uem_rfhead` uses UEM-enhanced input. For the main MD²Net setting, select `uem_rfhead` with `ciou=0.30` and `nwd=0.70`. MD²Net achieved **32.3% mAP50–95 at seed 0** and **32.4% on average across the three seeds**.

## Datasets

Obtain the images and annotations from the providers under their original terms of use. Image and instance counts refer to the evaluation splits.

| Dataset | Configuration | Classes in YAML | Images | Annotated instances |
| :--- | :--- | ---: | ---: | ---: |
| [Trash-ICRA19](https://irvlab.cs.umn.edu/resources/trash-icra19) | `data.yaml` | 3 | 820 | 1,064 |
| [Common Objects Underwater (COU)](https://irvlab.cs.umn.edu/resources/cou-common-objects-underwater) | `COU.yaml` | 24 | 1,968 | 3,358 |

Set `train`, `val` and `test` in the selected YAML to your local image directories. Keep the class order aligned with the annotation IDs. Trash-ICRA19 uses `0 = plastic`, `1 = bio` and `2 = rov`. The COU experiment uses its own training images and class labels.

## Experimental setup

The reported experiments used Ubuntu 22.04 LTS, Python 3.12, PyTorch 2.3.0, CUDA 12.1 and an NVIDIA GeForce RTX 3090 with 24 GB of memory.

| Setting | Value |
| :--- | :--- |
| Input resolution | 640 × 640 pixels |
| Batch size | 16 |
| Maximum training epochs | 200 |
| Early-stopping patience | 100 epochs |
| Optimizer selection | Automatic |
| Mixed precision | Enabled |
| Box regression weights in MD²Net | 0.30 CIoU + 0.70 NWD |
| NWD scale constant | 12.8 grid cells |

**Dependency compatibility.** The repository’s `requirements.txt` pins PyTorch 2.2.2 and torchvision 0.17.2. Its FlashAttention wheel targets CPython 3.11, CUDA 11 and Linux x86-64. Match these packages to your local Python, PyTorch and CUDA versions before installation. `RFAHead.py` also imports `einops`.

## Training and validation

Use a local YOLOv13 installation with `UnderwaterEnhance` and `RFAHead` registered in the model parser. The MD²Net configuration applies UEM before the backbone, uses RFAHead at each detection scale and combines CIoU and NWD in the box loss.

Table 1 of the manuscript lists the training settings. The commands below use `data.yaml` for Trash-ICRA19. For COU, use `COU.yaml` for both training and validation.

Run the following commands from the repository root. Replace `yolov13n.yaml` with the path to your configured model YAML and `best.pt` with the checkpoint from that training run.

```bash
python train.py --model yolov13n.yaml --data data.yaml --epochs 200 --batch 16 --imgsz 640 --seed 0
python val.py --weights best.pt --data data.yaml --batch 16 --imgsz 640 --conf 0.001 --iou 0.7 --max-det 300
```

Use `python train.py --help` or `python val.py --help` to view the available options. For the repeated runs, set `--seed` to 1 and 2 in turn and validate the corresponding checkpoints.

## Diagnostics

From the repository root, extract the scripts and preview the sweep commands. Use the CSV files above for the reported loss mixtures. The script’s default grid omits the main NWD weight of 0.70.

```bash
python -m zipfile -e diagnostics.zip .
python diagnostics/mixing_weight_sweep.py --data data.yaml --dry-run
```

| Script in `diagnostics/` | How to use it |
| :--- | :--- |
| `count_bias_sweep.py` | Supply `--preds` with a JSON list of per-image records containing `gt`, `detections` and `iou_matrix`. Each detection needs a confidence `conf` and an integer `id` indexing its IoU row. The script writes precision, recall and relative count bias by threshold to CSV. |
| `cou_quality_stratified.py` | In your evaluator, call `image_quality_metrics()` and `assign_tertiles()` to group COU images by brightness, contrast or colour cast. Evaluate predictions within each group. |
| `paired_feature_analysis.py` | Pass P3 attention weights and features from the trained model to the diagnostic functions. Compare the same images at a fixed checkpoint with UEM enabled and bypassed. |
| `mixing_weight_sweep.py` | Use `--dry-run` to preview commands. Automated sweeps need a trainer that accepts the variant and loss weights and writes `metrics.csv` for each run. The included `train.py` runs one model configuration at a time. |

## Citation

If you use these components or results, please cite the manuscript and identify the code version you used.

> Hu, Z., Cheng, Y., Zhou, J., & Zhao, L. *MD²Net: Task-driven enhancement and Wasserstein box regression for benthic debris detection*. Submitted to *Ecological Informatics*.

[Zenodo archive](https://doi.org/10.5281/zenodo.25475863) · [Data and code sharing policy, Huettmann & Arhonditsis (2023)](https://doi.org/10.1016/j.ecoinf.2023.102132)

## Acknowledgements

This work builds on [YOLOv13](https://arxiv.org/abs/2506.17733), [RFAConv](https://doi.org/10.1016/j.patcog.2026.113208), and [normalized Gaussian Wasserstein distance](https://arxiv.org/abs/2110.13389). We thank the teams that released Trash-ICRA19 and COU.
