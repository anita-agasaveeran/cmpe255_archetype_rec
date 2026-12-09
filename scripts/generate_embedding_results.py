# Generate Part C embedding analysis and visualizations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
    get_result_directory,
)

from archetyperec.evaluation.archetype_analysis import (
    load_archetype_artifacts,
    export_archetype_results,
)

from archetyperec.evaluation.clustering import (
    compare_clustering_methods,
    calculate_kmeans_elbow,
    export_clustering_results,
)

from archetyperec.evaluation.dimensionality_reduction import (
    compare_dimensionality_methods,
    compare_archetypes_with_pca,
    export_dimensionality_results,
)

from archetyperec.visualization.training_plots import (
    generate_training_plots,
)

from archetyperec.visualization.metric_plots import (
    generate_model_comparison_plots,
)

from archetyperec.visualization.archetype_plots import (
    generate_archetype_plots,
)

from archetyperec.visualization.clustering_plots import (
    generate_clustering_plots,
)

from archetyperec.visualization.dimensionality_plots import (
    generate_dimensionality_plots,
)

from archetyperec.visualization.embedding_projector import (
    generate_game_embedding_projector,
    validate_projector_outputs,
)

# ============================================================
# CONFIGURATION
# ============================================================
RUN_DIR = None
COMPARISON_PATH = None
DATASET_NAME = None
DATASET_PATHS = None

# ============================================================
# LOAD CONFIGURATION
# ============================================================
def load_configuration():
    global RUN_DIR
    global COMPARISON_PATH
    global DATASET_NAME
    global DATASET_PATHS

    args, config, paths = parse_dataset_arguments(
        "Generate dataset-specific embedding analysis."
    )

    # Prevent unverified real-data execution.
    if args.dataset not in ("synthetic", "full"):
        raise ValueError(
            "Real-data embedding analysis requires "
            "verified model artifacts and evaluation splits."
        )

    RUN_DIR = paths["model_dir"]
    COMPARISON_PATH = paths["comparison_path"]
    DATASET_NAME = paths["dataset"]
    DATASET_PATHS = paths

    print("Dataset:", DATASET_NAME)
    print("Run prefix:", paths["run_prefix"])
    print("Model directory:", RUN_DIR)
    print("Comparison file:", COMPARISON_PATH)
    print("Results directory:", paths["results"])

    return config

# ============================================================
# DISPLAY ANALYSIS HEADINGS
# ============================================================
def print_heading(name):
    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)


# ============================================================
# VALIDATE GENERATED FILES
# ============================================================
def validate_output_files(output_dir, filenames):
    output_dir = Path(output_dir)

    for filename in filenames:
        path = output_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty output file: {path}"
            )

        print(f"{filename}: PASSED")

# ============================================================
# TRAINING AND MODEL COMPARISON
# ============================================================
def generate_ranking_results(config):
    print_heading("Training and model comparison")
    evaluation = config["evaluation"]
    paths = config["paths"]

    ks = tuple(evaluation["k_values"])
    dpi = config["visualization"]["dpi"]

    training_dir = (
        Path(paths["training"]) / DATASET_NAME
    )

    comparison_dir = (
        Path(paths["model_comparison"]) / DATASET_NAME
    )

    generate_training_plots(
        RUN_DIR / "metrics.json",
        training_dir,
        ks=ks,
        primary_metric=evaluation["primary_metric"],
        dpi=dpi,
    )

    generate_model_comparison_plots(
        COMPARISON_PATH,
        comparison_dir,
        ks=ks,
        dpi=dpi,
    )

    validate_output_files(
        training_dir,
        [
            "training_loss.png",
            "validation_ndcg.png",
            "validation_recall.png",
            "early_stopping.png",
        ],
    )

    validate_output_files(
        comparison_dir,
        [
            "recall_comparison.png",
            "precision_comparison.png",
            "hit_rate_comparison.png",
            "ndcg_comparison.png",
            "metrics_vs_k.png",
        ],
    )

    print("\nTraining and model comparison: PASSED")

# ============================================================
# LOAD EMBEDDINGS AND ARCHETYPE ARTIFACTS
# ============================================================
def load_embedding_inputs():
    print_heading("Embedding input validation")
    artifacts = load_archetype_artifacts(
        RUN_DIR
    )

    with np.load(
        RUN_DIR / "ids.npz",
        allow_pickle=False,
    ) as identifiers:

        user_ids = identifiers["user_ids"]
        item_ids = identifiers["item_ids"]

    items = pd.read_parquet(
        RUN_DIR / "items.parquet"
    )

    items["item_id"] = items["item_id"].astype(str)
    user_ids = user_ids.astype(str)
    item_ids = item_ids.astype(str)

    if len(user_ids) != len(
        artifacts["user_factors"]
    ):
        raise ValueError(
            "Player identifiers do not match embeddings."
        )

    if len(item_ids) != len(
        artifacts["item_factors"]
    ):
        raise ValueError(
            "Game identifiers do not match embeddings."
        )

    if set(item_ids) != set(items["item_id"]):
        raise ValueError(
            "Game metadata does not match identifiers."
        )

    if len(user_ids) != len(
        artifacts["weights"]
    ):
        raise ValueError(
            "Player weights do not match identifiers."
        )

    print("Players:", len(user_ids))
    print("Games:", len(item_ids))
    print("Archetypes:", len(artifacts["archetypes"]))
    print(
        "Player embedding shape:",
        artifacts["user_factors"].shape,
    )

    print(
        "Game embedding shape:",
        artifacts["item_factors"].shape,
    )

    print("Embedding input validation: PASSED")

    return artifacts, user_ids, item_ids, items

# ============================================================
# BASE ARCHETYPE ANALYSIS
# ============================================================
def generate_base_archetype_results(
    config,
    artifacts,
    item_ids,
    items,
):

    print_heading("Base archetype analysis")

    output_dir = (
        Path(config["paths"]["archetypes"])
        / DATASET_NAME
    )

    # Preserve the full variance sweep table before exporting
    # the base archetype analysis.

    variance_path = (
        output_dir / "archetype_variance.csv"
    )

    variance_results = None

    if variance_path.is_file():
        existing = pd.read_csv(variance_path)

        if len(existing) > 1:
            variance_results = existing.copy()

    export_archetype_results(
        artifacts,
        item_ids,
        items,
        output_dir,
        top_n=20,
    )

    if variance_results is not None:
        variance_results.to_csv(
            variance_path,
            index=False,
        )

    tag_lift = pd.read_csv(
        output_dir / "archetype_tag_lift.csv"
    )

    generate_archetype_plots(
        artifacts,
        tag_lift,
        output_dir,
        variance_results=variance_results,
        sample_size=5000,
        random_seed=config["evaluation"]["random_seed"],
        dpi=config["visualization"]["dpi"],
    )

    validate_output_files(
        output_dir,
        [
            "archetype_distribution.csv",
            "membership_entropy.csv",
            "archetype_variance.csv",
            "archetype_top_games.csv",
            "archetype_tag_lift.csv",
            "archetype_distinctive_tags.csv",
            "archetype_distribution.png",
            "archetype_mean_weights.png",
            "archetype_membership_entropy.png",
            "archetype_corners.png",
            "archetype_tag_lift.png",
            "archetype_reconstruction_errors.png",
        ],
    )

    print("\nBase archetype analysis: PASSED")


# ============================================================
# CLUSTERING COMPARISON
# ============================================================

def generate_clustering_results(
    config,
    artifacts,
):

    print_heading("Clustering comparison")

    settings = config["evaluation"]["clustering"]

    random_seed = config["evaluation"]["random_seed"]

    output_dir = (
        Path(config["paths"]["clustering"])
        / DATASET_NAME
    )

    comparison = compare_clustering_methods(
        artifacts["user_factors"],
        artifacts["weights"],
        methods=tuple(settings["methods"]),
        k=len(artifacts["archetypes"]),
        sample_size=settings["sample_size"],
        random_seed=random_seed,
        hdbscan_min_cluster_size=(
            settings["hdbscan_min_cluster_size"]
        ),
    )

    elbow_results = calculate_kmeans_elbow(
        comparison["sampled_embeddings"],
        k_values=settings["k_values"],
        random_seed=random_seed,
    )

    export_clustering_results(
        comparison,
        elbow_results,
        output_dir,
    )

    generate_clustering_plots(
        comparison,
        elbow_results,
        output_dir,
        dpi=config["visualization"]["dpi"],
    )

    validate_output_files(
        output_dir,
        [
            "clustering_metrics.csv",
            "cluster_sizes.csv",
            "kmeans_elbow.csv",
            "clustering_silhouette.png",
            "clustering_davies_bouldin.png",
            "clustering_calinski_harabasz.png",
            "clustering_comparison.png",
            "cluster_size_distribution.png",
            "kmeans_elbow.png",
        ],
    )

    print("\nClustering comparison: PASSED")


# ============================================================
# DIMENSIONALITY REDUCTION
# ============================================================

def generate_dimensionality_results(
    config,
    artifacts,
):

    print_heading("Dimensionality reduction")

    settings = (
        config["evaluation"]["dimensionality_reduction"]
    )

    random_seed = config["evaluation"]["random_seed"]

    output_dir = (
        Path(config["paths"]["dimensionality_reduction"])
        / DATASET_NAME
    )

    comparison = compare_dimensionality_methods(
        artifacts["user_factors"],
        artifacts["weights"],
        methods=tuple(settings["methods"]),
        sample_size=settings["sample_size"],
        random_seed=random_seed,
        tsne_perplexity=settings["tsne_perplexity"],
        umap_n_neighbors=settings["umap_n_neighbors"],
        umap_min_dist=settings["umap_min_dist"],
    )

    reconstruction_results = compare_archetypes_with_pca(
        artifacts["user_factors"],
        artifacts["weights"],
        artifacts["archetypes"],
        artifacts["center"],
        random_seed=random_seed,
    )

    export_dimensionality_results(
        comparison,
        reconstruction_results,
        output_dir,
    )

    generate_dimensionality_plots(
        comparison,
        reconstruction_results,
        output_dir,
        dpi=config["visualization"]["dpi"],
    )

    validate_output_files(
        output_dir,
        [
            "pca_explained_variance.csv",
            "archetypes_vs_pca.csv",
            "pca_projection.csv",
            "tsne_projection.csv",
            "umap_projection.csv",
            "pca_explained_variance.png",
            "pca_projection.png",
            "tsne_projection.png",
            "umap_projection.png",
            "dimensionality_comparison.png",
            "archetypes_vs_pca.png",
        ],
    )

    print("\nDimensionality reduction: PASSED")


# ============================================================
# TENSORBOARD GAME EMBEDDING PROJECTOR
# ============================================================

def generate_tensorboard_results(
    config,
    artifacts,
):

    print_heading("TensorBoard embedding projector")

    output_dir = get_result_directory(
        DATASET_PATHS,
        "tensorboard",
    )

    projector_config = (
        output_dir / "projector_config.pbtxt"
    )

    n_games, n_dimensions = (
        artifacts["item_factors"].shape
    )

    if projector_config.is_file():
        print(
            "Existing projector found. "
            "Validating saved outputs."
        )

    else:
        generate_game_embedding_projector(
            RUN_DIR,
            output_dir,
            tag="game_embeddings",
        )

    verification = validate_projector_outputs(
        output_dir,
        expected_rows=n_games,
        expected_dimensions=n_dimensions,
    )

    print("Games:", verification["n_games"])
    print("Dimensions:", verification["n_dimensions"])
    print("\nTensorBoard projector: PASSED")

# ============================================================
# MAIN ANALYSIS PROCESS
# ============================================================
def main():
    start = time.perf_counter()
    print_heading("Part C embedding analysis")
    config = load_configuration()
    generate_ranking_results(config)
    (
        artifacts,
        user_ids,
        item_ids,
        items,
    ) = load_embedding_inputs()

    generate_base_archetype_results(
        config,
        artifacts,
        item_ids,
        items,
    )

    generate_clustering_results(
        config,
        artifacts,
    )

    generate_dimensionality_results(
        config,
        artifacts,
    )

    generate_tensorboard_results(
        config,
        artifacts,
    )

    elapsed = time.perf_counter() - start
    print_heading("Embedding analysis complete")

    print("Training visualizations: PASSED")
    print("Model comparison: PASSED")
    print("Base archetype analysis: PASSED")
    print("Clustering comparison: PASSED")
    print("Dimensionality reduction: PASSED")
    print("TensorBoard projector: PASSED")
    print(
        f"\nTotal execution time: {elapsed:.2f} seconds"
    )

if __name__ == "__main__":
    main()