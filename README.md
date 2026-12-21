# MD²Net

**Task-driven enhancement and Wasserstein box regression for benthic debris detection**

MD²Net builds on YOLOv13n to detect debris in images of the seabed. It learns image corrections jointly with the detector, applies receptive-field attention at multiple scales, and uses a distance-based penalty to refine bounding boxes.

[Source files](#source-files) · [Results](#results) · [Datasets](#datasets) · [Experimental setup](#experimental-setup) · [Citation](#citation)

> **Release status**  
> This repository currently shares selected model components and a training example. The complete training pipeline, model configurations, evaluation scripts, and trained weights are outside the scope of this release.

## Source files

| File | What to look for |
| :--- | :--- |
| [block.py](./block.py) | `UnderwaterEnhance` implements the underwater enhancement module (UEM). It combines learned colour, edge, and brightness adjustments through a gated residual connection. |
| [RFAHead.py](./RFAHead.py) | `RFAConv` learns spatial weights within each receptive field. `RFAHead` applies these blocks at each feature scale before predicting classes and boxes. |
| [metrics.py](./metrics.py) | `wasserstein_loss` computes the normalized Wasserstein similarity between predicted and reference boxes. The regression penalty is one minus this similarity. |
| [train.py](./train.py) | Example training call for a local YOLOv13 project. The model and dataset paths refer to the original training environment. |

### Using the source files

To inspect the components locally, clone the repository and open the files above.

```bash
git clone https://github.com/whitejyy/MD2Net.git
cd MD2Net
```

The modules depend on the YOLOv13 package structure. Running `train.py` requires a compatible checkout with the custom layers registered, a matching model YAML, a dataset YAML, and the training loss integrated into the detector. The script starts training when executed. Review its paths before running it.

## Results

The following validation results come from Tables 2 and 3 of the manuscript. All metrics are percentages. Each model was trained separately on each dataset.

| Dataset | Detector | Precision | Recall | mAP50 | mAP50–95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Trash-ICRA19 | YOLOv13n | 48.9 | 40.3 | 45.0 | 28.1 |
| Trash-ICRA19 | **MD²Net** | **49.9** | **46.6** | **48.6** | **32.3** |
| COU | YOLOv13n | 89.5 | 83.2 | 88.4 | 77.2 |
| COU | **MD²Net** | **91.9** | **85.7** | **89.6** | **78.2** |

Compared with YOLOv13n, MD²Net increased mAP50–95 by **4.2 percentage points on Trash-ICRA19** and **1.0 percentage point on COU**. This metric averages detection performance over IoU thresholds from 0.50 to 0.95 in steps of 0.05.

## Datasets

The links below lead to the dataset providers. Image and instance counts refer to the evaluation splits used in the study.

| Dataset | Classes | Images | Annotated instances |
| :--- | ---: | ---: | ---: |
| [Trash-ICRA19](https://irvlab.cs.umn.edu/resources/trash-icra19) | 3 | 820 | 1,064 |
| [Common Objects Underwater (COU)](https://irvlab.cs.umn.edu/resources/cou-common-objects-underwater) | 24 | 1,968 | 3,358 |

Trash-ICRA19 is the primary dataset for the component comparisons. Its labels cover plastic, biological objects, and remotely operated vehicles. The COU experiment uses its own training images and class labels.

## Experimental setup

The reported experiments used Ubuntu 22.04 LTS, Python 3.12, PyTorch 2.3.0, CUDA 12.1, and an NVIDIA GeForce RTX 3090 with 24 GB of memory.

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

The manuscript also examines how image quality affects detection on COU, how confidence thresholds affect object counts, how enhancement changes attention and gradients, and how box regression weights affect performance across training seeds.

## Citation

If you use these components, please cite the manuscript and the repository version you used.

> Hu, Z., Cheng, Y., Zhou, J., & Zhao, L. *MD²Net: Task-driven enhancement and Wasserstein box regression for benthic debris detection*. Manuscript under review.

## Acknowledgements

This work builds on [YOLOv13](https://arxiv.org/abs/2506.17733), [RFAConv](https://doi.org/10.1016/j.patcog.2026.113208), and [normalized Gaussian Wasserstein distance](https://arxiv.org/abs/2110.13389). We thank the teams that released Trash-ICRA19 and COU.
