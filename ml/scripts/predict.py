import json
from typing import Literal

import click

from ml.data_utils import read_csv_dataset, add_bias_term
from ml.model import LinearRegressionGD, LogisticRegressionGD


ModelType = Literal["linear", "logistic"]


@click.command()
@click.option("--csv", "csv_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--header/--no-header", default=True)
@click.option("--target-col", type=int, default=-1)
@click.option("--model", "model_type", type=click.Choice(["linear", "logistic"]), required=True)
@click.option("--model-path", type=click.Path(exists=True, dir_okay=False), required=True)
def main(
    csv_path: str,
    header: bool,
    target_col: int,
    model_type: ModelType,
    model_path: str,
) -> None:
    data = read_csv_dataset(csv_path, has_header=header, target_col=target_col)
    X = add_bias_term(data.features)

    if model_type == "linear":
        model = LinearRegressionGD.load(model_path)
        preds = model.predict(X)
    else:
        model = LogisticRegressionGD.load(model_path)
        preds = model.predict(X)

    click.echo(json.dumps({"predictions": preds}, indent=2))


if __name__ == "__main__":
    main()

