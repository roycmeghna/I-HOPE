import csv
import math
import os
import random

import click


@click.command()
@click.option("--task", type=click.Choice(["regression", "classification"]), default="regression")
@click.option("--n-samples", type=int, default=1000)
@click.option("--n-features", type=int, default=3)
@click.option("--noise", type=float, default=0.1)
@click.option("--seed", type=int, default=42)
@click.option("--out", "out_csv", type=click.Path(dir_okay=False), default="/workspace/ml/data/synth.csv")
def main(task: str, n_samples: int, n_features: int, noise: float, seed: int, out_csv: str) -> None:
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    headers = [f"x{i+1}" for i in range(n_features)] + ["y"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        # Random ground-truth weights and bias
        weights = [rng.uniform(-2, 2) for _ in range(n_features)]
        bias = rng.uniform(-1, 1)

        for _ in range(n_samples):
            x = [rng.uniform(-1, 1) for _ in range(n_features)]
            if task == "regression":
                y = sum(w * xi for w, xi in zip(weights, x)) + bias + rng.gauss(0.0, noise)
            else:
                z = sum(w * xi for w, xi in zip(weights, x)) + bias
                p = 1.0 / (1.0 + math.exp(-z))
                y = 1 if rng.random() < p else 0
            writer.writerow([*x, y])

    click.echo(out_csv)


if __name__ == "__main__":
    main()

