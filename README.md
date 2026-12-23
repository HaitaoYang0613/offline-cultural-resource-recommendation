# Offline Cultural Resource Recommendation

This repository contains the data and Python implementation for an offline recommendation experiment with cultural heritage resources. A conservative deep Q-network learns from 500 logged interactions across 99 users. Given the site description, sensor context, time of day and previous interaction, it scores four resource types: sculpture, musical instrument, religious artifact and craft.

![Offline recommendation module and proposed classroom deployment architecture](docs/framework.png)

*Figure 1 from the manuscript. The scripts implement the offline recommendation experiment. The classroom deployment shown in the figure is proposed.*

## Run the experiment

From the repository root, use a Python environment with the dependencies listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python prepare.py
python train.py
```

Preparation reads the bundled `cultural_heritage_dataset.csv`, splits users before fitting text and sensor transformations, and orders each user's interactions by timestamp. The training, validation and test sets contain 344, 85 and 71 interactions respectively. By default, the script reconstructs a seeded partition matching the published counts. To reuse an existing partition, run `python prepare.py --users users.json` with user ID lists under the keys `train`, `validation` and `test`.

## Models and evaluation

Training runs seven seeds for each of five variants: the full model, a model without the conservative penalty, and models without sensor, semantic or interaction-history features. The reward combines feedback, whether the interaction was a view, and normalized duration. Validation metrics guide checkpoint selection.

The held-out metrics are Huber loss, mean absolute temporal-difference error and the fraction of greedy predictions matching the logged artifact type. Each bootstrap interval summarizes variation across training seeds evaluated on the same test records.

## Results on disk

| Path under `reproduction/` | Contents |
| --- | --- |
| `users.json`, `data.json` | User partition and input provenance |
| `preprocessing.joblib`, `transitions.csv` | Fitted transformations and ordered state transitions |
| `<variant>/<seed>/` | Selected checkpoint, training history and per-record validation and test predictions |
| `runs.csv`, `summary.csv` | Per-run metrics and aggregate estimates with 95% bootstrap intervals |
| `bootstrap_indices.npy` | Seed resampling indices used for the intervals |

The manuscript settings are transcribed in `reported_settings.json`. The dataset is identified there as [Cultural Heritage Learning Dataset for IoT](https://www.kaggle.com/datasets/ziya07/cultural-heritage-learning-dataset-for-iot).
