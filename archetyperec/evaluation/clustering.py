# Clustering evaluation for Part C.

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    HDBSCAN,
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from archetyperec.evaluation.archetype_analysis import (
    validate_archetype_weights,
)

DEFAULT_METHODS = (
    "archetypal_analysis",
    "kmeans",
    "gaussian_mixture",
    "ward",
    "hdbscan",
)

DEFAULT_K_VALUES = tuple(range(2, 11))

# ============================================================
# EMBEDDING VALIDATION
# ============================================================
def validate_embeddings(embeddings):
    # Validate the player embedding matrix.
    matrix = np.asarray(embeddings, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(
            "Embeddings must be two-dimensional."
        )

    if matrix.shape[0] < 3:
        raise ValueError(
            "At least three embeddings are required."
        )

    if matrix.shape[1] == 0:
        raise ValueError(
            "Embeddings cannot have zero features."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    return matrix


def validate_cluster_count(k, n_samples):
    # Validate the requested number of clusters.
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
    ):
        raise ValueError(
            "Cluster count must be an integer."
        )

    if not 2 <= k < n_samples:
        raise ValueError(
            "Cluster count must be between 2 "
            "and the number of samples minus one."
        )

    return int(k)

def validate_cluster_labels(labels, n_samples):
    # Validate cluster labels and their alignment.
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError(
            "Cluster labels must be one-dimensional."
        )

    if len(labels) != n_samples:
        raise ValueError(
            "Cluster labels must match the embeddings."
        )

    try:
        numeric = labels.astype(float)

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Cluster labels must be integers."
        ) from error

    if not np.isfinite(numeric).all():
        raise ValueError(
            "Cluster labels contain non-finite values."
        )

    if not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(
            "Cluster labels must be integers."
        )

    if (numeric < -1).any():
        raise ValueError(
            "Cluster labels cannot be below -1."
        )

    return numeric.astype(int)

# ============================================================
# REPRODUCIBLE EMBEDDING SAMPLING
# ============================================================
def sample_embeddings(
    embeddings,
    sample_size=5000,
    random_seed=42,
):
    # Select a reproducible sample of player embeddings.
    matrix = validate_embeddings(embeddings)
    if (
        isinstance(sample_size, (bool, np.bool_))
        or not isinstance(sample_size, (int, np.integer))
        or sample_size < 3
    ):
        raise ValueError(
            "Sample size must be an integer of at least 3."
        )

    n_samples = len(matrix)
    if sample_size >= n_samples:
        indices = np.arange(n_samples)

    else:
        rng = np.random.default_rng(random_seed)
        indices = np.sort(
            rng.choice(
                n_samples,
                size=sample_size,
                replace=False,
            )
        )

    return matrix[indices], indices

# ============================================================
# ARCHETYPAL ANALYSIS ASSIGNMENTS
# ============================================================
def assign_archetype_clusters(weights):
    # Assign each player to their dominant archetype."""
    weights = validate_archetype_weights(weights)

    return np.argmax(weights, axis=1).astype(int)

# ============================================================
# CLUSTERING ALGORITHMS
# ============================================================
def fit_kmeans(
    embeddings,
    k,
    random_seed=42,
):
    # Fit K-Means++ and return labels and inertia.
    matrix = validate_embeddings(embeddings)
    k = validate_cluster_count(k, len(matrix))
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=random_seed,
    )

    labels = model.fit_predict(matrix)

    return labels, float(model.inertia_)

def fit_gaussian_mixture(
    embeddings,
    k,
    random_seed=42,
):
    # Fit a Gaussian Mixture Model.
    matrix = validate_embeddings(embeddings)
    k = validate_cluster_count(k, len(matrix))
    model = GaussianMixture(
        n_components=k,
        covariance_type="full",
        reg_covar=1e-6,
        n_init=3,
        random_state=random_seed,
    )

    return model.fit_predict(matrix)

def fit_ward_clustering(
    embeddings,
    k,
):
    # Fit hierarchical clustering using Ward linkage.
    matrix = validate_embeddings(embeddings)
    k = validate_cluster_count(k, len(matrix))
    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward",
    )

    return model.fit_predict(matrix)

def fit_hdbscan(
    embeddings,
    min_cluster_size=30,
):
    # Fit density-based clustering and identify noise.
    matrix = validate_embeddings(embeddings)
    if (
        isinstance(min_cluster_size, (bool, np.bool_))
        or not isinstance(
            min_cluster_size,
            (int, np.integer),
        )
        or not 2 <= min_cluster_size <= len(matrix)
    ):
        raise ValueError(
            "Invalid HDBSCAN minimum cluster size."
        )

    model = HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        metric="euclidean",
        copy=True,
    )

    return model.fit_predict(matrix)

# ============================================================
# CLUSTERING EVALUATION METRICS
# ============================================================
def evaluate_clustering(
    embeddings,
    labels,
):
    # Calculate clustering quality and player coverage.
    matrix = validate_embeddings(embeddings)
    labels = validate_cluster_labels(
        labels,
        len(matrix),
    )

    # HDBSCAN uses -1 to identify noise points.
    valid_mask = labels != -1
    valid_embeddings = matrix[valid_mask]
    valid_labels = labels[valid_mask]

    n_samples = len(matrix)
    n_clustered = int(valid_mask.sum())
    n_noise = n_samples - n_clustered
    n_clusters = len(np.unique(valid_labels))
    result = {
        "n_samples": n_samples,
        "n_clustered": n_clustered,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "coverage": n_clustered / n_samples,
        "noise_share": n_noise / n_samples,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }

    # Internal metrics require at least two clusters
    # and fewer clusters than clustered samples.
    if not 2 <= n_clusters < n_clustered:
        return result

    result["silhouette"] = float(
        silhouette_score(
            valid_embeddings,
            valid_labels,
        )
    )

    result["davies_bouldin"] = float(
        davies_bouldin_score(
            valid_embeddings,
            valid_labels,
        )
    )

    result["calinski_harabasz"] = float(
        calinski_harabasz_score(
            valid_embeddings,
            valid_labels,
        )
    )

    return result

# ============================================================
# CLUSTER SIZE DISTRIBUTION
# ============================================================
def summarize_cluster_sizes(
    labels,
    method,
):
    # Summarize the number of players in each cluster."""

    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError(
            "Cluster labels cannot be empty."
        )

    labels = validate_cluster_labels(
        labels,
        len(labels),
    )

    unique_labels, counts = np.unique(
        labels,
        return_counts=True,
    )

    rows = []

    for label, count in zip(unique_labels, counts):
        rows.append({
            "method": method,
            "cluster_id": int(label),
            "cluster_label": (
                "Noise"
                if label == -1
                else f"Cluster {label + 1}"
            ),
            "n_users": int(count),
            "user_share": float(count / len(labels)),
            "is_noise": bool(label == -1),
        })

    return pd.DataFrame(rows)

# ============================================================
# K-MEANS ELBOW ANALYSIS
# ============================================================
def calculate_kmeans_elbow(
    embeddings,
    k_values=DEFAULT_K_VALUES,
    random_seed=42,
):
    # Evaluate K-Means++ across multiple cluster counts.
    matrix = validate_embeddings(embeddings)
    k_values = tuple(k_values)
    if not k_values:
        raise ValueError(
            "At least one cluster count is required."
        )

    k_values = tuple(
        validate_cluster_count(k, len(matrix))
        for k in k_values
    )

    if len(set(k_values)) != len(k_values):
        raise ValueError(
            "Cluster counts must be unique."
        )

    rows = []

    for k in sorted(k_values):
        labels, inertia = fit_kmeans(
            matrix,
            k=k,
            random_seed=random_seed,
        )

        result = evaluate_clustering(
            matrix,
            labels,
        )

        rows.append({
            "k": k,
            "inertia": inertia,
            "silhouette": result["silhouette"],
            "davies_bouldin": result["davies_bouldin"],
            "calinski_harabasz": (
                result["calinski_harabasz"]
            ),
        })

    return pd.DataFrame(rows)

# ============================================================
# COMPLETE CLUSTERING COMPARISON
# ============================================================
def compare_clustering_methods(
    embeddings,
    archetype_weights,
    methods=DEFAULT_METHODS,
    k=None,
    sample_size=5000,
    random_seed=42,
    hdbscan_min_cluster_size=30,
):
    # Compare clustering methods on the same player sample.
    matrix = validate_embeddings(embeddings)
    weights = validate_archetype_weights(
        archetype_weights
    )

    if len(weights) != len(matrix):
        raise ValueError(
            "Archetype weights must match "
            "the player embeddings."
        )

    methods = tuple(methods)
    if not methods:
        raise ValueError(
            "At least one clustering method is required."
        )

    if len(set(methods)) != len(methods):
        raise ValueError(
            "Clustering methods must be unique."
        )

    unknown = set(methods) - set(DEFAULT_METHODS)
    if unknown:
        raise ValueError(
            f"Unknown clustering methods: {sorted(unknown)}"
        )

    # Use the same sampled players for every method.
    sampled, indices = sample_embeddings(
        matrix,
        sample_size=sample_size,
        random_seed=random_seed,
    )

    sampled_weights = weights[indices]

    # Match traditional clustering to the number
    # of archetypes unless another count is requested.
    if k is None:
        k = weights.shape[1]

    fixed_count_methods = {
        "kmeans",
        "gaussian_mixture",
        "ward",
    }

    if fixed_count_methods.intersection(methods):
        k = validate_cluster_count(
            k,
            len(sampled),
        )

    metric_rows = []
    size_frames = []
    assignments = {}

    for method in methods:
        inertia = np.nan

        if method == "archetypal_analysis":
            labels = assign_archetype_clusters(
                sampled_weights
            )

            requested_k = weights.shape[1]

        elif method == "kmeans":
            labels, inertia = fit_kmeans(
                sampled,
                k=k,
                random_seed=random_seed,
            )

            requested_k = k

        elif method == "gaussian_mixture":
            labels = fit_gaussian_mixture(
                sampled,
                k=k,
                random_seed=random_seed,
            )

            requested_k = k

        elif method == "ward":
            labels = fit_ward_clustering(
                sampled,
                k=k,
            )

            requested_k = k

        elif method == "hdbscan":
            labels = fit_hdbscan(
                sampled,
                min_cluster_size=(
                    hdbscan_min_cluster_size
                ),
            )

            requested_k = np.nan

        # Validate the labels returned by each algorithm.
        labels = validate_cluster_labels(
            labels,
            len(sampled),
        )

        # Calculate clustering quality and coverage.
        result = evaluate_clustering(
            sampled,
            labels,
        )

        result["method"] = method
        result["inertia"] = inertia
        result["requested_k"] = requested_k
        metric_rows.append(result)
        size_frames.append(
            summarize_cluster_sizes(
                labels,
                method,
            )
        )

        assignments[method] = labels

    return {
        "metrics": pd.DataFrame(metric_rows),
        "cluster_sizes": pd.concat(
            size_frames,
            ignore_index=True,
        ),
        "assignments": assignments,
        "sample_indices": indices,
        "sampled_embeddings": sampled,
    }

# ============================================================
# RESULT EXPORT
# ============================================================
def export_clustering_results(
    comparison,
    elbow_results,
    output_dir,
):
    # Export clustering metrics, sizes, and elbow results.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "clustering_metrics.csv": (
            comparison["metrics"]
        ),
        "cluster_sizes.csv": (
            comparison["cluster_sizes"]
        ),
        "kmeans_elbow.csv": elbow_results,
    }

    paths = []
    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    return paths