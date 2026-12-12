# Verify synthetic LightGCN failure analysis

import json
from pathlib import Path
import numpy as np
import pandas as pd

from archetyperec.eval.metrics import top_k
from archetyperec.evaluation.ranking_metrics import (
    validate_per_user_metrics,
)

from archetyperec.evaluation.segment_analysis import (
    build_user_segments,
    assign_dominant_archetypes,
)

from archetyperec.evaluation.beyond_accuracy import (
    validate_recommendations,
    calculate_training_popularity,
    assign_long_tail_items,
)

from archetyperec.evaluation.failure_analysis import (
    export_failure_results,
    select_failure_cases,
)

from archetyperec.visualization.failure_plots import (
    generate_failure_plots,
)

RUN_DIR = Path("artifacts/synthetic_part_c_lightgcn")
OUTPUT_DIR = Path(
    "results/failure_cases/synthetic"
)

K_VALUES = (10, 20, 50)
PRIMARY_K = 20
MODEL_NAME = "lightgcn"

# ============================================================
# 1. LOAD MODEL ARTIFACTS
# ============================================================
print("\n1. LOADING MODEL ARTIFACTS")

with np.load(RUN_DIR / "embeddings.npz") as data:
    user_factors = data["user_factors"]
    item_factors = data["item_factors"]

with np.load(RUN_DIR / "ids.npz") as data:
    user_ids = data["user_ids"].astype(str)
    item_ids = data["item_ids"].astype(str)

with np.load(RUN_DIR / "archetypes.npz") as data:
    weights = data["S"]

with open(RUN_DIR / "metrics.json") as file:
    original_metrics = json.load(file)["test"]

assert user_factors.shape[0] == len(user_ids)
assert item_factors.shape[0] == len(item_ids)
assert weights.shape[0] == len(user_ids)
assert user_factors.shape[1] == item_factors.shape[1]
assert np.isfinite(user_factors).all()
assert np.isfinite(item_factors).all()
assert len(set(user_ids)) == len(user_ids)
assert len(set(item_ids)) == len(item_ids)

print("Players:", len(user_ids))
print("Games:", len(item_ids))
print("Embedding dimensions:", user_factors.shape[1])
print("Archetypes:", weights.shape[1])

# ============================================================
# 2. LOAD INTERACTION DATA
# ============================================================
print("\n2. LOADING INTERACTION DATA")

interactions = pd.read_parquet(
    "data/synthetic/interactions.parquet"
)

interactions["user_id"] = (
    interactions["user_id"].astype(str)
)

interactions["item_id"] = (
    interactions["item_id"].astype(str)
)

train = interactions.loc[
    interactions["split"] == "train"
].copy()

validation = interactions.loc[
    interactions["split"] == "val"
].copy()

test = interactions.loc[
    interactions["split"] == "test"
].copy()

print("Training interactions:", len(train))
print("Validation interactions:", len(validation))
print("Test interactions:", len(test))

user_index = {
    user_id: index
    for index, user_id in enumerate(user_ids)
}

item_index = {
    item_id: index
    for index, item_id in enumerate(item_ids)
}

assert set(interactions["user_id"]).issubset(
    user_index
)

assert set(interactions["item_id"]).issubset(
    item_index
)

train_pairs = set(
    zip(train["user_id"], train["item_id"])
)

validation_pairs = set(
    zip(validation["user_id"], validation["item_id"])
)

test_pairs = set(
    zip(test["user_id"], test["item_id"])
)

assert train_pairs.isdisjoint(test_pairs)
assert validation_pairs.isdisjoint(test_pairs)
assert train_pairs.isdisjoint(validation_pairs)

print("Interaction split validation: PASSED")

# ============================================================
# 3. RECONSTRUCT RECOMMENDATION SCORES
# ============================================================
print("\n3. RECONSTRUCTING RECOMMENDATION SCORES")
scores = np.asarray(
    user_factors @ item_factors.T,
    dtype=np.float32,
)

assert scores.shape == (
    len(user_ids),
    len(item_ids),
)

assert np.isfinite(scores).all()
print("Score matrix:", scores.shape)
excluded = pd.concat(
    [train, validation],
    ignore_index=True,
)

excluded_users = (
    excluded["user_id"]
    .map(user_index)
    .to_numpy(dtype=int)
)

excluded_items = (
    excluded["item_id"]
    .map(item_index)
    .to_numpy(dtype=int)
)

scores[
    excluded_users,
    excluded_items,
] = -np.inf

eligible_counts = np.isfinite(scores).sum(axis=1)

assert (eligible_counts >= max(K_VALUES)).all()
print("Excluded training and validation games.")
print("Minimum eligible games:", eligible_counts.min())

# ============================================================
# 4. CONSTRUCT HELD-OUT TEST MATRIX
# ============================================================
print("\n4. CONSTRUCTING TEST RELEVANCE MATRIX")

truth = np.zeros(
    (len(user_ids), len(item_ids)),
    dtype=bool,
)

test_users = (
    test["user_id"]
    .map(user_index)
    .to_numpy(dtype=int)
)

test_items = (
    test["item_id"]
    .map(item_index)
    .to_numpy(dtype=int)
)

truth[test_users, test_items] = True

assert not truth[
    excluded_users,
    excluded_items,
].any()

evaluated_users = np.flatnonzero(
    truth.sum(axis=1) > 0
)

assert len(evaluated_users) == int(
    original_metrics["n_users"]
)

print("Evaluated players:", len(evaluated_users))
print("Test relevance matrix:", truth.shape)
print("Test exclusion validation: PASSED")

# ============================================================
# 5. GENERATE RANKED RECOMMENDATIONS
# ============================================================
print("\n5. GENERATING RANKED RECOMMENDATIONS")
kmax = max(K_VALUES)
ranked = top_k(
    scores[evaluated_users],
    kmax,
)

assert ranked.shape == (
    len(evaluated_users),
    kmax,
)

selected_scores = np.take_along_axis(
    scores[evaluated_users],
    ranked,
    axis=1,
)

assert np.isfinite(selected_scores).all()
hits = np.take_along_axis(
    truth[evaluated_users],
    ranked,
    axis=1,
)

n_relevant = truth[evaluated_users].sum(axis=1)
discounts = 1.0 / np.log2(
    np.arange(2, kmax + 2)
)

print("Ranked recommendation matrix:", ranked.shape)

# ============================================================
# 6. CALCULATE PER-USER RANKING METRICS
# ============================================================
print("\n6. CALCULATING PER-USER METRICS")
per_user_metrics = pd.DataFrame({
    "user_id": user_ids[evaluated_users],
    "model": MODEL_NAME,
})

for k in K_VALUES:
    h = hits[:, :k]
    n_hit = h.sum(axis=1)

    dcg = (
        h * discounts[:k]
    ).sum(axis=1)

    idcg = np.cumsum(
        discounts[:k]
    )[np.minimum(n_relevant, k) - 1]

    per_user_metrics[f"recall@{k}"] = (
        n_hit / n_relevant
    )

    per_user_metrics[f"precision@{k}"] = (
        n_hit / k
    )

    per_user_metrics[f"hit@{k}"] = (
        n_hit > 0
    ).astype(int)

    per_user_metrics[f"ndcg@{k}"] = (
        dcg / idcg
    )

validate_per_user_metrics(
    per_user_metrics,
    ks=K_VALUES,
)

print("Per-user metric shape:", per_user_metrics.shape)

# ============================================================
# 7. VERIFY AGAINST ORIGINAL MODEL METRICS
# ============================================================
print("\n7. VERIFYING ORIGINAL EVALUATION METRICS")
verification_records = []
for k in K_VALUES:
    for metric in (
        "recall",
        "precision",
        "hit",
        "ndcg",
    ):

        column = f"{metric}@{k}"
        reconstructed = float(
            per_user_metrics[column].mean()
        )

        original = float(
            original_metrics[column]
        )

        difference = abs(
            reconstructed - original
        )

        passed = np.isclose(
            reconstructed,
            original,
            atol=1e-6,
            rtol=0,
        )

        verification_records.append({
            "metric": column,
            "original": original,
            "reconstructed": reconstructed,
            "absolute_difference": difference,
            "passed": bool(passed),
        })

verification = pd.DataFrame(
    verification_records
)

print(
    verification.to_string(
        index=False,
        float_format=lambda value: f"{value:.10f}",
    )
)

if not verification["passed"].all():
    raise RuntimeError(
        "Reconstructed metrics do not match "
        "the original evaluation. "
        "No experimental results were exported."
    )

print("\nALL 12 RANKING METRICS MATCH")

# ============================================================
# 8. BUILD RECOMMENDATION DATAFRAME
# ============================================================
print("\n8. BUILDING RECOMMENDATION DATAFRAME")
recommendations = pd.DataFrame({
    "user_id": np.repeat(
        user_ids[evaluated_users],
        kmax,
    ),

    "model": MODEL_NAME,

    "item_id": item_ids[
        ranked.ravel()
    ],

    "rank": np.tile(
        np.arange(1, kmax + 1),
        len(evaluated_users),
    ),
})

validate_recommendations(
    recommendations
)

recommended_pairs = set(
    zip(
        recommendations["user_id"],
        recommendations["item_id"],
    )
)

assert recommended_pairs.isdisjoint(train_pairs)
assert recommended_pairs.isdisjoint(validation_pairs)

print("Recommendation records:", len(recommendations))
print("Recommendation validation: PASSED")

# ============================================================
# 9. BUILD PLAYER SEGMENTS
# ============================================================
print("\n9. BUILDING PLAYER SEGMENTS")

segments = build_user_segments(
    train
)

archetype_segments = assign_dominant_archetypes(
    user_ids,
    weights,
)

segments = segments.merge(
    archetype_segments,
    on="user_id",
    how="left",
    validate="one_to_one",
)

assert len(segments) == len(user_ids)
assert segments["dominant_archetype"].notna().all()

print("\nActivity segments:")
print(
    segments["activity_segment"].value_counts()
)

print("\nPopularity segments:")
print(
    segments["popularity_segment"].value_counts()
)

print("\nDominant archetypes:")
print(
    segments["dominant_archetype"].value_counts()
)

# ============================================================
# 10. CALCULATE TRAINING GAME POPULARITY
# ============================================================
print("\n10. CALCULATING TRAINING GAME POPULARITY")
item_popularity = calculate_training_popularity(
    train,
    item_ids,
)

item_popularity = assign_long_tail_items(
    item_popularity,
    long_tail_quantile=0.80,
)

print(
    "Popular games:",
    int((~item_popularity["is_long_tail"]).sum()),
)

print(
    "Long-tail games:",
    int(item_popularity["is_long_tail"].sum()),
)

# ============================================================
# 11. EXPORT FAILURE ANALYSIS TABLES
# ============================================================
print("\n11. EXPORTING FAILURE ANALYSIS TABLES")
csv_paths = export_failure_results(
    per_user_metrics,
    segments,
    OUTPUT_DIR,
    recommendations=recommendations,
    item_popularity=item_popularity,
    ks=K_VALUES,
    primary_k=PRIMARY_K,
)

for path in csv_paths:
    print(
        path.name,
        f"({path.stat().st_size:,} bytes)",
    )

# ============================================================
# 12. GENERATE FAILURE ANALYSIS FIGURES
# ============================================================
print("\n12. GENERATING FAILURE ANALYSIS FIGURES")
figure_paths = generate_failure_plots(
    OUTPUT_DIR,
    primary_k=PRIMARY_K,
    dpi=300,
)

for path in figure_paths:
    print(
        path.name,
        f"({path.stat().st_size:,} bytes)",
    )

# ============================================================
# 13. PRINT EXPERIMENTAL RESULTS
# ============================================================
print("\n13. FAILURE ANALYSIS RESULTS")

for filename in (
    "failure_rates.csv",
    "activity_failure_rates.csv",
    "popularity_failure_rates.csv",
    "archetype_failure_rates.csv",
    "light_player_failures.csv",
    "success_vs_failure.csv",
):

    path = OUTPUT_DIR / filename
    if path.exists():
        print("\n" + filename)
        print(
            pd.read_csv(path).to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

# ============================================================
# 14. INSPECT INDIVIDUAL FAILURE CASES
# ============================================================
print("\n14. INDIVIDUAL FAILURE CASES")

failure_cases = select_failure_cases(
    per_user_metrics,
    segments,
    k=PRIMARY_K,
    max_cases=5,
)

display_columns = [
    "user_id",
    "model",
    "activity_segment",
    "interaction_count",
    "dominant_archetype",
    "hit@20",
    "outcome",
]

print(
    failure_cases[display_columns].to_string(
        index=False
    )
)

# ============================================================
# 15. SAVE LOCAL INTEGRATION INPUTS
# ============================================================
print("\n15. SAVING LOCAL INTEGRATION INPUTS")

local_output = RUN_DIR / "part_c_evaluation"
local_output.mkdir(
    parents=True,
    exist_ok=True,
)

per_user_metrics.to_parquet(
    local_output / "per_user_metrics.parquet",
    index=False,
)

recommendations.to_parquet(
    local_output / "recommendations.parquet",
    index=False,
)

segments.to_parquet(
    local_output / "user_segments.parquet",
    index=False,
)

item_popularity.to_parquet(
    local_output / "item_popularity.parquet",
    index=False,
)

verification.to_csv(
    local_output / "metric_verification.csv",
    index=False,
)

print("Local integration directory:", local_output)

# ============================================================
# FINAL VALIDATION
# ============================================================
assert len(csv_paths) == 6
assert len(figure_paths) == 7
assert all(
    path.exists() and path.stat().st_size > 0
    for path in csv_paths + figure_paths
)

print("\n" + "=" * 60)
print("SYNTHETIC FAILURE ANALYSIS COMPLETE")
print("=" * 60)
print("Model:", MODEL_NAME)
print("Evaluated players:", len(evaluated_users))
print("Recommended games per player:", kmax)
print("Recommendation records:", len(recommendations))
print("Verified ranking metrics:", len(verification))
print("Analysis CSV files:", len(csv_paths))
print("Visualization PNG files:", len(figure_paths))
print("Results directory:", OUTPUT_DIR)