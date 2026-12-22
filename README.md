# MD²Net

*Task-driven enhancement and Wasserstein box regression for benthic debris detection*

[Code](https://github.com/whitejyy/MD2Net) · [Trash-ICRA19](https://irvlab.cs.umn.edu/resources/trash-icra19) · [Validation results](results/peaks.csv)

## Box regression experiments

The records cover four RFAHead configurations from Tables 4e and 4f. Each configuration uses seeds 0, 1 and 2.

| Input | Folder prefix | NWD weights |
| :--- | :--- | :--- |
| Original RGB | `rfhead_` | 0.25, 0.50, 0.75 |
| UEM output | `uem_rfhead_` | 0.50 |

Each run has a `results.csv` file with one row per epoch. The [index](results/peaks.csv) lists the epoch with the highest validation mAP50-95 and the five metrics at that epoch.

For Table 4e, use seed 0. For Table 4f, use the three mAP50-95 values to calculate the mean and sample standard deviation. Multiply by 100 and round only the final values to one decimal place.
