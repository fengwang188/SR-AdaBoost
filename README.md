# SR-AdaBoost

Implementation of **Sample-Routed AdaBoost Based on Class-Contrast Fuzzy Granulation (SR-AdaBoost)**.

## Layout

- `sr_adaboost/fg_adaboost_core.py`: discrete AdaBoost (Li Hang, Algorithm 8.1) and base FG-AdaBoost wrapper.
- `sr_adaboost/fuzzy_granulation_features.py`: train-fold preprocessing, mutual-information subspace selection, class-wise reference selection, and 12-dim class-contrast features.
- `sr_adaboost/self_relation_only.py`: self-relation exclusion for training reference rows.
- `sr_adaboost/sample_routed_adaboost.py`: repeated OOF confidence thresholding and sample-level routing.
- `experiments/`: preprocessing, main ablation, baseline comparison, sensitivity, statistical test, multi-class OvR, efficiency, prospective validation (`run_prospective_validation.py`), and network anomaly detection (`run_ids_benchmark.py`, `plot_ids_results.py`) scripts.
- `examples/quickstart.py`: minimal runnable example on scikit-learn's Breast Cancer dataset.

## Requirements

Python 3.10+ and packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python examples/quickstart.py
```

## Reproducing Paper Experiments

Put the 14 raw dataset archives in `raw_data/` (file names and label mappings are listed in `experiments/preprocess.py`), then run:

```bash
python experiments/preprocess.py
python experiments/run_sample_routed.py
python experiments/run_eight_baselines.py
python experiments/run_sensitivity.py
python experiments/run_baseline_stats.py
python experiments/run_prospective_validation.py
```

For the network anomaly detection validation (Section 4.3), place `KDDTrain+.txt`, `KDDTest+.txt`, `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`, and `CICIDS2017_sample.csv` under `raw_data/ids/`, then run:

```bash
python experiments/run_ids_benchmark.py --resume
python experiments/plot_ids_results.py
```

## License

MIT
