# Reusable per-user evaluation for recommendation

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

from archetyperec.eval.metrics import top_k
from archetyperec.evaluation.ranking_metrics import (
    validate_per_user_metrics,
)

from archetyperec.evaluation.beyond_accuracy import (
    validate_recommendations,
)

DEFAULT_K_VALUES = (10, 20, 50)
DEFAULT_METRICS = (
    "recall",
    "precision",
    "hit",
    "ndcg",
)

# ============================================================
# SAVED EMBEDDING MODEL
# ============================================================
class SavedEmbeddingModel:
    # Generate scores from previously trained embeddings.
    def __init__(
        self,
        user_factors,
        item_factors,
        name="embedding_model",
    ):

        self.user_factors = np.asarray(
            user_factors,
            dtype=np.float32,
        )

        self.item_factors = np.asarray(
            item_factors,
            dtype=np.float32,
        )

        self.name = name

        if (
            self.user_factors.ndim != 2
            or self.item_factors.ndim != 2
        ):
            raise ValueError(
                "Embeddings must be two-dimensional."
            )

        if (
            self.user_factors.size == 0
            or self.item_factors.size == 0
        ):
            raise ValueError(
                "Embeddings cannot be empty."
            )

        if (
            self.user_factors.shape[1]
            != self.item_factors.shape[1]
        ):
            raise ValueError(
                "Embedding dimensions do not match."
            )

        if not (
            np.isfinite(self.user_factors).all()
            and np.isfinite(self.item_factors).all()
        ):
            raise ValueError(
                "Embeddings contain non-finite values."
            )

    def score(self, users):
        return (
            self.user_factors[users]
            @ self.item_factors.T
        )

# ============================================================
# LOAD SAVED EMBEDDINGS
# ============================================================
def load_saved_embedding_model(
    run_dir,
    user_ids,
    item_ids,
    model_name,
):

    run_dir = Path(run_dir)

    with np.load(run_dir / "ids.npz") as ids:
        if not np.array_equal(
            ids["user_ids"],
            np.asarray(user_ids),
        ):
            raise ValueError(
                "Saved user identifiers do not match."
            )

        if not np.array_equal(
            ids["item_ids"],
            np.asarray(item_ids),
        ):
            raise ValueError(
                "Saved item identifiers do not match."
            )

    with np.load(
        run_dir / "embeddings.npz"
    ) as embeddings:
        model = SavedEmbeddingModel(
            embeddings["user_factors"],
            embeddings["item_factors"],
            name=model_name,
        )

    if model.user_factors.shape[0] != len(user_ids):
        raise ValueError(
            "User embedding count does not match."
        )

    if model.item_factors.shape[0] != len(item_ids):
        raise ValueError(
            "Item embedding count does not match."
        )

    return model

# ============================================================
# VALIDATE EVALUATION INPUTS
# ============================================================
def validate_evaluation_inputs(
    truth,
    exclude,
    user_ids,
    item_ids,
    ks,
):

    if not (
        sp.issparse(truth)
        and sp.issparse(exclude)
    ):
        raise ValueError(
            "Truth and exclusion matrices must be sparse."
        )

    truth = truth.tocsr(copy=True)
    exclude = exclude.tocsr(copy=True)
    truth.sum_duplicates()
    exclude.sum_duplicates()
    truth.eliminate_zeros()
    exclude.eliminate_zeros()

    for matrix in (truth, exclude):
        if not np.isfinite(matrix.data).all():
            raise ValueError(
                "Interaction matrices must be finite."
            )

        if (matrix.data < 0).any():
            raise ValueError(
                "Interaction values cannot be negative."
            )

    if truth.shape != exclude.shape:
        raise ValueError(
            "Interaction matrix shapes do not match."
        )

    if truth.shape != (
        len(user_ids),
        len(item_ids),
    ):
        raise ValueError(
            "Identifiers do not match matrix dimensions."
        )

    for identifiers in (user_ids, item_ids):
        series = pd.Series(identifiers)
        if series.isna().any():
            raise ValueError(
                "Identifiers cannot be missing."
            )

        if series.duplicated().any():
            raise ValueError(
                "Identifiers must be unique."
            )

    if truth.multiply(exclude).nnz > 0:
        raise ValueError(
            "Test interactions overlap excluded interactions."
        )

    ks = tuple(ks)
    if not ks:
        raise ValueError(
            "At least one K value is required."
        )

    if any(
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or k <= 0
        for k in ks
    ):
        raise ValueError(
            "K values must be positive integers."
        )

    if len(set(ks)) != len(ks):
        raise ValueError(
            "K values must be unique."
        )

    ks = tuple(sorted(ks))
    if max(ks) > len(item_ids):
        raise ValueError(
            "K exceeds the number of catalog items."
        )

    evaluated_users = np.flatnonzero(
        np.diff(truth.indptr) > 0
    )

    if len(evaluated_users) == 0:
        raise ValueError(
            "No users have held-out test interactions."
        )

    eligible = (
        truth.shape[1]
        - np.diff(exclude[evaluated_users].indptr)
    )

    if (eligible < max(ks)).any():
        raise ValueError(
            "Some users have insufficient eligible items."
        )

    return truth, exclude, ks, evaluated_users

# ============================================================
# GENERATE PER-USER METRICS AND RECOMMENDATIONS
# ============================================================
def evaluate_model_per_user(
    model,
    truth,
    exclude,
    user_ids,
    item_ids,
    model_name=None,
    ks=DEFAULT_K_VALUES,
    batch_users=2048,
):

    if (
        isinstance(batch_users, (bool, np.bool_))
        or not isinstance(
            batch_users,
            (int, np.integer),
        )
        or batch_users <= 0
    ):
        raise ValueError(
            "Batch size must be a positive integer."
        )

    user_ids = np.asarray(user_ids)
    item_ids = np.asarray(item_ids)
    truth, exclude, ks, users = (
        validate_evaluation_inputs(
            truth,
            exclude,
            user_ids,
            item_ids,
            ks,
        )
    )

    model_name = (
        model_name
        if model_name is not None
        else getattr(model, "name", "unknown")
    )

    if not isinstance(model_name, str):
        raise ValueError(
            "Model name must be a string."
        )

    if not model_name.strip():
        raise ValueError(
            "Model name cannot be empty."
        )

    kmax = max(ks)
    discounts = 1.0 / np.log2(
        np.arange(2, kmax + 2)
    )

    metric_batches = []
    recommendation_batches = []
    for start in range(
        0,
        len(users),
        batch_users,
    ):

        batch = users[
            start:start + batch_users
        ]

        scores = np.array(
            model.score(batch),
            dtype=np.float32,
            copy=True,
        )

        if scores.shape != (
            len(batch),
            len(item_ids),
        ):
            raise ValueError(
                "Model returned an invalid score shape."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Model returned non-finite scores."
            )

        excluded = exclude[batch].tocoo()
        scores[
            excluded.row,
            excluded.col,
        ] = -np.inf

        ranked = top_k(
            scores,
            kmax,
        )

        ranked_scores = np.take_along_axis(
            scores,
            ranked,
            axis=1,
        )

        if not np.isfinite(ranked_scores).all():
            raise ValueError(
                "Ranking contains excluded items."
            )

        relevant = truth[batch]
        hits = np.take_along_axis(
            relevant.toarray() > 0,
            ranked,
            axis=1,
        )

        n_relevant = np.diff(
            relevant.indptr
        )

        records = pd.DataFrame({
            "user_id": user_ids[batch],
            "model": model_name,
        })

        for k in ks:
            h = hits[:, :k]
            n_hit = h.sum(axis=1)
            dcg = (
                h * discounts[:k]
            ).sum(axis=1)

            idcg = np.cumsum(
                discounts[:k]
            )[np.minimum(n_relevant, k) - 1]
            records[f"recall@{k}"] = (
                n_hit / n_relevant
            )

            records[f"precision@{k}"] = (
                n_hit / k
            )

            records[f"hit@{k}"] = (
                n_hit > 0
            ).astype(int)

            records[f"ndcg@{k}"] = (
                dcg / idcg
            )

        metric_batches.append(records)
        recommendation_batches.append(
            pd.DataFrame({
                "user_id": np.repeat(
                    user_ids[batch],
                    kmax,
                ),
                "model": model_name,
                "item_id": item_ids[
                    ranked.ravel()
                ],
                "rank": np.tile(
                    np.arange(1, kmax + 1),
                    len(batch),
                ),
            })
        )

    per_user_metrics = pd.concat(
        metric_batches,
        ignore_index=True,
    )

    recommendations = pd.concat(
        recommendation_batches,
        ignore_index=True,
    )

    validate_per_user_metrics(
        per_user_metrics,
        ks=ks,
    )

    validate_recommendations(
        recommendations
    )

    return per_user_metrics, recommendations

# ============================================================
# VERIFY RECONSTRUCTED METRICS
# ============================================================
def verify_model_metrics(
    per_user_metrics,
    original_metrics,
    ks=DEFAULT_K_VALUES,
    tolerance=1e-6,
):

    if (
        not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            "Tolerance must be finite and non-negative."
        )

    validate_per_user_metrics(
        per_user_metrics,
        ks=ks,
    )

    models = per_user_metrics["model"].unique()
    if len(models) != 1:
        raise ValueError(
            "Verify one model at a time."
        )

    model_name = models[0]
    if "n_users" in original_metrics:
        if len(per_user_metrics) != float(
            original_metrics["n_users"]
        ):
            raise ValueError(
                "Evaluated user count does not match."
            )

    records = []

    for k in ks:
        for metric in DEFAULT_METRICS:
            column = f"{metric}@{k}"

            if column not in original_metrics:
                raise ValueError(
                    f"Missing original metric: {column}"
                )

            original = float(
                original_metrics[column]
            )

            if not (
                np.isfinite(original)
                and 0 <= original <= 1
            ):
                raise ValueError(
                    f"Invalid original metric: {column}"
                )

            reconstructed = float(
                per_user_metrics[column].mean()
            )

            difference = abs(
                reconstructed - original
            )

            records.append({
                "model": model_name,
                "metric": column,
                "original": original,
                "reconstructed": reconstructed,
                "absolute_difference": difference,
                "passed": bool(
                    difference <= tolerance
                ),
            })

    return pd.DataFrame(records)

# ============================================================
# COMBINE MODEL EVALUATION RESULTS
# ============================================================
def combine_model_evaluations(
    metric_frames,
    recommendation_frames,
    ks=DEFAULT_K_VALUES,
):

    metric_frames = list(metric_frames)
    recommendation_frames = list(
        recommendation_frames
    )

    if not metric_frames or not recommendation_frames:
        raise ValueError(
            "Evaluation results cannot be empty."
        )

    if len(metric_frames) != len(
        recommendation_frames
    ):
        raise ValueError(
            "Evaluation frame counts do not match."
        )

    metrics = pd.concat(
        metric_frames,
        ignore_index=True,
    )

    recommendations = pd.concat(
        recommendation_frames,
        ignore_index=True,
    )

    validate_per_user_metrics(
        metrics,
        ks=ks,
    )

    validate_recommendations(
        recommendations
    )

    expected_models = set(metrics["model"])

    if expected_models != set(
        recommendations["model"]
    ):
        raise ValueError(
            "Model names do not match."
        )

    user_sets = [
        set(group["user_id"])
        for _, group in metrics.groupby("model")
    ]

    if any(
        users != user_sets[0]
        for users in user_sets[1:]
    ):
        raise ValueError(
            "Models must evaluate the same users."
        )

    metric_pairs = set(
        zip(
            metrics["model"],
            metrics["user_id"],
        )
    )

    recommendation_pairs = set(
        zip(
            recommendations["model"],
            recommendations["user_id"],
        )
    )

    if metric_pairs != recommendation_pairs:
        raise ValueError(
            "Metric and recommendation users do not match."
        )

    counts = recommendations.groupby(
        ["model", "user_id"]
    ).size()

    if not (counts == max(ks)).all():
        raise ValueError(
            "Recommendation list lengths do not match K."
        )

    return metrics, recommendations