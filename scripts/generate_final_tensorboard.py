import json
from pathlib import Path

import yaml
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "popularity",
    "itemknn",
    "svd",
    "lightgcn",
)

def main():
    # Set the TensorBoard output directory.
    output = ROOT / "results/tensorboard/full"
    output.mkdir(parents=True, exist_ok=True)

    # Export saved test metrics for all four models.
    for model in MODELS:
        metrics_path = (
            ROOT / "artifacts"
            / f"final_{model}"
            / "metrics.json"
        )

        data = json.loads(metrics_path.read_text())
        test_metrics = data["test"]

        writer = SummaryWriter(
            log_dir=str(output / "test_metrics" / model)
        )

        for name, value in test_metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(
                    f"test/{name}",
                    value,
                    0,
                )

        writer.close()

        print(f"{model}: test scalars saved")

    # Load the actual final LightGCN configuration.
    config_path = (
        ROOT / "artifacts/final_lightgcn/config.yaml"
    )

    config = yaml.safe_load(config_path.read_text())
    model_config = config["model"]
    hparams = {
        "model": model_config["name"],
        "dim": model_config["dim"],
        "layers": model_config["layers"],
        "learning_rate": model_config["lr"],
        "regularization": model_config["reg"],
        "batch_size": model_config["batch_size"],
        "edge_dropout": model_config["edge_dropout"],
        "max_epochs": model_config["epochs"],
        "patience": model_config["patience"],
        "archetypes": config["archetypes"]["k"],
        "seed": config["split"]["seed"],
    }

    # Load the verified LightGCN test results.
    metrics_path = (
        ROOT / "artifacts/final_lightgcn/metrics.json"
    )

    data = json.loads(metrics_path.read_text())

    metrics = {
        f"hparam/{name}": float(value)
        for name, value in data["test"].items()
        if isinstance(value, (int, float))
    }

    # Save the final model configuration and metrics.
    writer = SummaryWriter(
        log_dir=str(output / "hparams")
    )

    writer.add_hparams(
        hparams,
        metrics,
        run_name="final_lightgcn",
    )

    writer.close()

    print("LightGCN HParams saved")
    print("Models exported:", len(MODELS))
    print("Output directory:", output)
    print("FINAL TENSORBOARD EXPORT: COMPLETE")


if __name__ == "__main__":
    main()