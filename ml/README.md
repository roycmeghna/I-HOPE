# Minimal ML Scaffold (Pure Python)

This project provides a lightweight ML scaffold that runs on stock Python (3.13-ready) without heavy native dependencies. It includes:

- Data utilities to load CSVs and split into train/test
- Pure-Python Linear and Logistic Regression (gradient descent)
- Training and prediction CLIs
- Synthetic data generator

## Setup

Create a virtual environment and install requirements:

```bash
python3 -m pip install --user virtualenv
python3 -m virtualenv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

If a venv already exists at `/workspace/ml/.venv`, you can use it instead:

```bash
. /workspace/ml/.venv/bin/activate
```

## Generate Synthetic Data

Regression:

```bash
python -m scripts.generate_synth_data --task regression --n-samples 1000 --n-features 3 --noise 0.1 --out data/reg.csv
```

Classification:

```bash
python -m scripts.generate_synth_data --task classification --n-samples 1000 --n-features 3 --noise 0.1 --out data/cls.csv
```

## Train

Linear regression:

```bash
python -m scripts.train --csv data/reg.csv --model linear --lr 0.05 --epochs 800 --out models/lin.json
```

Logistic regression:

```bash
python -m scripts.train --csv data/cls.csv --model logistic --lr 0.1 --epochs 800 --out models/log.json
```

Flags:

- `--header/--no-header` toggle header presence (default header)
- `--target-col` index of target column (default -1)
- `--test-size` fraction for test split (default 0.2)
- `--seed` RNG seed (default 42)

## Predict

```bash
python -m scripts.predict --csv data/reg.csv --model linear --model-path models/lin.json
```

```bash
python -m scripts.predict --csv data/cls.csv --model logistic --model-path models/log.json
```

## Notes

- Features are auto-augmented with a bias term in training and prediction.
- The implementations are educational and optimized for clarity rather than speed.

