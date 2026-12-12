# Dimensionality reduction and reconstruction analysis.

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from archetyperec.evaluation.clustering import (
    validate_embeddings,
    sample_embeddings,
    assign_archetype_clusters,
)

from archetyperec.evaluation.archetype_analysis import (
    validate_archetype_weights,
    reconstruct_user_embeddings,
    calculate_explained_variance,
)

DEFAULT_METHODS = ("pca", "tsne", "umap")

# ============================================================
# INPUT VALIDATION
# ============================================================
def validate_component_count(n_components, embeddings):
    # Validate the requested number of dimensions.
    matrix = validate_embeddings(embeddings)
    if (
        isinstance(n_components, (bool, np.bool_))
        or not isinstance(n_components, (int, np.integer))
        or not 1 <= n_components <= min(matrix.shape)
    ):
        raise ValueError("Invalid number of components.")

    return int(n_components)

def validate_projection(projection, n_samples):
    # Validate a two-dimensional projection.
    matrix = np.asarray(projection, dtype=float)
    if matrix.shape != (n_samples, 2):
        raise ValueError(
            "Projection must have shape (n_samples, 2)."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Projection contains non-finite values."
        )

    return matrix

# ============================================================
# PRINCIPAL COMPONENT ANALYSIS
# ============================================================
def fit_pca(
    embeddings,
    n_components=2,
    random_seed=42,
):
    # Reduce embeddings using PCA.
    matrix = validate_embeddings(embeddings)
    n_components = validate_component_count(
        n_components,
        matrix,
    )

    model = PCA(
        n_components=n_components,
        random_state=random_seed,
    )

    projection = model.fit_transform(matrix)
    return {
        "projection": projection,
        "explained_variance": (
            model.explained_variance_ratio_
        ),
        "components": model.components_,
        "model": model,
    }

def calculate_pca_variance(
    embeddings,
    random_seed=42,
):
    # Calculate individual and cumulative PCA variance.
    matrix = validate_embeddings(embeddings)
    if np.allclose(matrix, matrix[0]):
        raise ValueError(
            "Embeddings must contain variation."
        )

    result = fit_pca(
        matrix,
        n_components=min(matrix.shape),
        random_seed=random_seed,
    )

    variance = result["explained_variance"]

    return pd.DataFrame({
        "component": np.arange(1, len(variance) + 1),
        "explained_variance": variance,
        "cumulative_variance": np.cumsum(variance),
    })

# ============================================================
# T-SNE
# ============================================================
def fit_tsne(
    embeddings,
    perplexity=30,
    random_seed=42,
):
    # Generate a two-dimensional t-SNE projection.
    matrix = validate_embeddings(embeddings)
    if (
        not np.isfinite(perplexity)
        or not 0 < perplexity < len(matrix)
    ):
        raise ValueError(
            "Perplexity must be positive and smaller "
            "than the number of samples."
        )

    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_seed,
        init="pca",
        learning_rate="auto",
    )

    projection = model.fit_transform(matrix)
    return validate_projection(
        projection,
        len(matrix),
    )

# ============================================================
# UMAP
# ============================================================
def fit_umap(
    embeddings,
    n_neighbors=15,
    min_dist=0.1,
    random_seed=42,
):
    # Generate a two-dimensional UMAP projection.
    from umap import UMAP
    matrix = validate_embeddings(embeddings)
    if (
        isinstance(n_neighbors, (bool, np.bool_))
        or not isinstance(n_neighbors, (int, np.integer))
        or not 2 <= n_neighbors < len(matrix)
    ):
        raise ValueError(
            "Invalid UMAP neighbor count."
        )

    if not np.isfinite(min_dist) or not 0 <= min_dist <= 1:
        raise ValueError(
            "UMAP minimum distance must be between 0 and 1."
        )

    model = UMAP(
        n_components=2,
        n_neighbors=int(n_neighbors),
        min_dist=min_dist,
        random_state=random_seed,
        n_jobs=1,
        init="random",
        compatibility_layout=True,
    )

    projection = model.fit_transform(matrix)
    return validate_projection(
        projection,
        len(matrix),
    )

# ============================================================
# RECONSTRUCTION COMPARISON
# ============================================================
def calculate_reconstruction_metrics(
    original,
    reconstructed,
):
    # Measure embedding reconstruction quality.
    original = validate_embeddings(original)
    reconstructed = np.asarray(
        reconstructed,
        dtype=float,
    )

    if original.shape != reconstructed.shape:
        raise ValueError(
            "Reconstructed embeddings must match "
            "the original embeddings."
        )

    if not np.isfinite(reconstructed).all():
        raise ValueError(
            "Reconstructed embeddings contain "
            "non-finite values."
        )

    differences = original - reconstructed
    return {
        "explained_variance": float(
            calculate_explained_variance(
                original,
                reconstructed,
            )
        ),
        "mse": float(
            np.mean(differences ** 2)
        ),
        "rmse": float(
            np.sqrt(np.mean(differences ** 2))
        ),
        "mean_reconstruction_error": float(
            np.linalg.norm(
                differences,
                axis=1,
            ).mean()
        ),
    }

def compare_archetypes_with_pca(
    embeddings,
    weights,
    archetypes,
    center,
    random_seed=42,
):
    # Compare archetypal analysis with matched-rank PCA.
    matrix = validate_embeddings(embeddings)
    weights = validate_archetype_weights(weights)
    archetypes = np.asarray(
        archetypes,
        dtype=float,
    )

    center = np.asarray(center, dtype=float)
    if len(weights) != len(matrix):
        raise ValueError(
            "Archetype weights must match embeddings."
        )

    if archetypes.shape != (
        weights.shape[1],
        matrix.shape[1],
    ):
        raise ValueError(
            "Invalid archetype matrix shape."
        )

    if center.shape != (matrix.shape[1],):
        raise ValueError(
            "Invalid center shape."
        )

    if not np.isfinite(archetypes).all():
        raise ValueError(
            "Archetypes contain non-finite values."
        )

    if not np.isfinite(center).all():
        raise ValueError(
            "Center contains non-finite values."
        )

    # K archetypes have at most K - 1 independent
    # affine dimensions because memberships sum to one.
    effective_dimensions = weights.shape[1] - 1
    validate_component_count(
        effective_dimensions,
        matrix,
    )

    reconstructed_archetypes = (
        reconstruct_user_embeddings(
            weights,
            archetypes,
            center,
        )
    )

    pca_result = fit_pca(
        matrix,
        n_components=effective_dimensions,
        random_seed=random_seed,
    )

    reconstructed_pca = (
        pca_result["model"].inverse_transform(
            pca_result["projection"]
        )
    )

    rows = []
    for method, reconstruction in (
        (
            "archetypal_analysis",
            reconstructed_archetypes,
        ),
        (
            "pca",
            reconstructed_pca,
        ),
    ):
        metrics = calculate_reconstruction_metrics(
            matrix,
            reconstruction,
        )

        rows.append({
            "method": method,
            "effective_dimensions": effective_dimensions,
            "n_users": len(matrix),
            **metrics,
        })

    return pd.DataFrame(rows)

# ============================================================
# COMPLETE DIMENSIONALITY REDUCTION
# ============================================================
def compare_dimensionality_methods(
    embeddings,
    archetype_weights,
    methods=DEFAULT_METHODS,
    sample_size=5000,
    random_seed=42,
    tsne_perplexity=30,
    umap_n_neighbors=15,
    umap_min_dist=0.1,
):
    # Compare projections using the same sampled players.
    matrix = validate_embeddings(embeddings)
    weights = validate_archetype_weights(
        archetype_weights
    )

    if len(matrix) != len(weights):
        raise ValueError(
            "Archetype weights must match embeddings."
        )

    if matrix.shape[1] < 2:
        raise ValueError(
            "At least two embedding features are required."
        )

    methods = tuple(methods)
    if not methods:
        raise ValueError(
            "At least one method is required."
        )

    if len(set(methods)) != len(methods):
        raise ValueError(
            "Methods must be unique."
        )

    unknown = set(methods) - set(DEFAULT_METHODS)
    if unknown:
        raise ValueError(
            f"Unknown methods: {sorted(unknown)}"
        )

    sampled, indices = sample_embeddings(
        matrix,
        sample_size=sample_size,
        random_seed=random_seed,
    )

    sampled_weights = weights[indices]
    dominant_labels = assign_archetype_clusters(
        sampled_weights
    )

    projections = {}
    for method in methods:
        if method == "pca":
            result = fit_pca(
                sampled,
                n_components=2,
                random_seed=random_seed,
            )

            projection = result["projection"]

        elif method == "tsne":
            projection = fit_tsne(
                sampled,
                perplexity=tsne_perplexity,
                random_seed=random_seed,
            )

        elif method == "umap":
            projection = fit_umap(
                sampled,
                n_neighbors=umap_n_neighbors,
                min_dist=umap_min_dist,
                random_seed=random_seed,
            )

        projections[method] = validate_projection(
            projection,
            len(sampled),
        )

    return {
        "projections": projections,
        "sample_indices": indices,
        "sampled_embeddings": sampled,
        "sampled_weights": sampled_weights,
        "dominant_labels": dominant_labels,
        "n_archetypes": weights.shape[1],
        "pca_variance": calculate_pca_variance(
            sampled,
            random_seed=random_seed,
        ),
    }

# ============================================================
# RESULT EXPORT
# ============================================================
def export_dimensionality_results(
    comparison,
    reconstruction_results,
    output_dir,
):
    # Export projections, PCA variance, and reconstruction.

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "pca_explained_variance.csv": (
            comparison["pca_variance"]
        ),
        "archetypes_vs_pca.csv": reconstruction_results,
    }

    for method, projection in (
        comparison["projections"].items()
    ):
        outputs[f"{method}_projection.csv"] = pd.DataFrame({
            "sample_index": comparison["sample_indices"],
            "x": projection[:, 0],
            "y": projection[:, 1],
            "dominant_archetype": (
                comparison["dominant_labels"] + 1
            ),
        })

    paths = []

    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    return paths