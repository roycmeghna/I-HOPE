import json
import os
from typing import Literal

import click

from ml.data_utils import read_csv_dataset, train_test_split, add_bias_term
from ml.model import (
    LinearRegressionGD,
    LogisticRegressionGD,
    mean_squared_error,
    accuracy_score,
)


ModelType = Literal["linear", "logistic"]


@click.command()
@click.option("--csv", "csv_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--header/--no-header", default=True, help="Whether CSV has a header row")
@click.option("--target-col", type=int, default=-1, help="Target column index (supports negative indexing)")
@click.option("--model", "model_type", type=click.Choice(["linear", "logistic"]), default="linear")
@click.option("--lr", "learning_rate", type=float, default=0.1)
@click.option("--epochs", "num_epochs", type=int, default=500)
@click.option("--test-size", type=float, default=0.2)
@click.option("--seed", type=int, default=42)
@click.option("--out", "model_out", type=click.Path(dir_okay=False), default="/workspace/ml/models/model.json")
def main(
    csv_path: str,
    header: bool,
    target_col: int,
    model_type: ModelType,
    learning_rate: float,
    num_epochs: int,
    test_size: float,
    seed: int,
    model_out: str,
) -> None:
    data = read_csv_dataset(csv_path, has_header=header, target_col=target_col)
    X = add_bias_term(data.features)
    y = data.targets

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, seed=seed)

    if model_type == "linear":
        model = LinearRegressionGD(learning_rate=learning_rate, num_epochs=num_epochs)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metric_name = "mse"
        metric_value = mean_squared_error(y_test, y_pred)
    else:
        model = LogisticRegressionGD(learning_rate=learning_rate, num_epochs=num_epochs)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metric_name = "accuracy"
        metric_value = accuracy_score(y_test, y_pred)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    model.save(model_out)

    result = {
        "model": model_type,
        "metric": metric_name,
        "value": metric_value,
        "model_path": model_out,
    }
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

