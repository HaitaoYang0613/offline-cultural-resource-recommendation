# Offline Cultural Resource Recommendation

This repository contains the data and Python implementation for an offline recommendation experiment with cultural heritage resources. A conservative deep Q-network learns from 500 logged interactions across 99 users. Given the site description, sensor context, time of day and previous interaction, it scores four resource types: sculpture, musical instrument, religious artifact and craft.

## Dataset

The original data are available from [Cultural Heritage Learning Dataset for IoT](https://www.kaggle.com/datasets/ziya07/cultural-heritage-learning-dataset-for-iot).

![Offline recommendation module and proposed classroom deployment architecture](docs/framework.png)

*The scripts implement the offline recommendation experiment. The classroom deployment shown in the figure is proposed.*

## Run the experiment

From the repository root, use a Python environment with the dependencies listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python prepare.py
python train.py
```

The training script runs the full model and four ablation variants with seven random seeds each, for a total of 35 training runs.
