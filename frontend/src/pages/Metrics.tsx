import { useEffect, useState } from "react";
import { api } from "../api";

/**
 * Part C owns the figures. sync-assets.mjs copies them into public/results at build
 * time, keeping one folder per analysis. A figure that cannot be loaded is hidden
 * rather than shown broken, so on a branch without Part C's work merged in the page
 * degrades to the served model's own numbers.
 */
type Figure = { file: string; caption: string };
type Group = { title: string; blurb: string; figures: Figure[] };

const GROUPS: Group[] = [
  {
    title: "Archetypes",
    blurb:
      "Archetypal analysis places six corners in the space of learned player vectors. Every " +
      "player is a mixture of them, which is what makes a recommendation decomposable.",
    figures: [
      {
        file: "archetypes/full/archetype_corners.png",
        caption: "Players plotted with the six archetypes as corners.",
      },
      {
        file: "archetypes/full/archetype_variance_explained.png",
        caption: "Variance explained against the number of archetypes.",
      },
      {
        file: "archetypes/full/archetype_distribution.png",
        caption: "Share of players dominated by each archetype.",
      },
      {
        file: "archetypes/full/archetype_tag_lift.png",
        caption: "Tags that distinguish each archetype, by lift over the catalogue rate.",
      },
    ],
  },
  {
    title: "Archetypes against standard clustering",
    blurb:
      "The same player vectors were clustered with k-means, Gaussian mixtures, Ward linkage " +
      "and HDBSCAN, and scored on silhouette, Davies-Bouldin and Calinski-Harabasz. Hard " +
      "clustering assigns each player one label; archetypal analysis does not.",
    figures: [
      {
        file: "clustering/full/clustering_comparison.png",
        caption: "Clustering methods compared on the same player vectors.",
      },
      {
        file: "clustering/full/clustering_silhouette.png",
        caption: "Silhouette score against the number of clusters.",
      },
      {
        file: "clustering/full/clustering_davies_bouldin.png",
        caption: "Davies-Bouldin index against the number of clusters.",
      },
      {
        file: "clustering/full/kmeans_elbow.png",
        caption: "k-means inertia against the number of clusters.",
      },
    ],
  },
  {
    title: "Dimensionality reduction",
    blurb:
      "PCA, t-SNE and UMAP projections of the player vectors, and how the archetype corners " +
      "sit against the principal components.",
    figures: [
      {
        file: "dimensionality_reduction/full/dimensionality_comparison.png",
        caption: "PCA, t-SNE and UMAP projections side by side.",
      },
      {
        file: "dimensionality_reduction/full/umap_projection.png",
        caption: "UMAP projection of the player vectors.",
      },
      {
        file: "dimensionality_reduction/full/archetypes_vs_pca.png",
        caption: "Archetype directions against the principal components.",
      },
    ],
  },
  {
    title: "Model comparison",
    blurb:
      "Every model ranks the full catalogue for every player on the same held-out split. " +
      "Intervals are over three seeds.",
    figures: [
      {
        file: "model_comparison/full/ndcg_confidence_intervals.png",
        caption: "nDCG@20 by model, with confidence intervals.",
      },
      {
        file: "model_comparison/full/metrics_vs_k.png",
        caption: "Each metric against the cut-off K.",
      },
    ],
  },
  {
    title: "Training",
    blurb: "LightGCN is trained with BPR loss and stopped on validation nDCG@20.",
    figures: [
      {
        file: "training/full/early_stopping.png",
        caption: "Validation nDCG@20 per epoch, with the selected epoch marked.",
      },
    ],
  },
  {
    title: "Beyond accuracy",
    blurb:
      "A recommender that only returns popular games scores well and is useless. Coverage, " +
      "popularity bias and long-tail share are reported alongside accuracy for that reason.",
    figures: [
      {
        file: "beyond_accuracy/full/coverage_comparison.png",
        caption: "Share of the catalogue each model ever recommends.",
      },
      {
        file: "beyond_accuracy/full/popularity_bias_comparison.png",
        caption: "Popularity of recommended games by model.",
      },
      {
        file: "beyond_accuracy/full/long_tail_comparison.png",
        caption: "Share of recommendations drawn from the long tail.",
      },
    ],
  },
  {
    title: "Where it fails",
    blurb:
      "Failure rates broken out by player activity and by dominant archetype, so the weak " +
      "cases are stated rather than averaged away.",
    figures: [
      {
        file: "failure_cases/full_cross_model/failure_rate_comparison.png",
        caption: "Failure rate by model.",
      },
      {
        file: "failure_cases/full_cross_model/archetype_failure_rates.png",
        caption: "Failure rate by the player's dominant archetype.",
      },
      {
        file: "user_segments/full/dominant_archetype_performance.png",
        caption: "Ranking quality by dominant archetype.",
      },
    ],
  },
];

const TOTAL = GROUPS.reduce((n, g) => n + g.figures.length, 0);

export default function Metrics() {
  const [model, setModel] = useState<Record<string, unknown> | null>(null);
  const [missing, setMissing] = useState<string[]>([]);

  useEffect(() => {
    api.model().then(setModel).catch(() => setModel(null));
  }, []);

  const hide = (file: string) =>
    setMissing((prev) => (prev.includes(file) ? prev : [...prev, file]));

  const test = (model?.test ?? null) as Record<string, number> | null;
  const groups = GROUPS.map((g) => ({
    ...g,
    figures: g.figures.filter((f) => !missing.includes(f.file)),
  })).filter((g) => g.figures.length > 0);

  return (
    <section>
      <h2>Metrics</h2>
      <p className="hint">
        Measured on a held-out test split, full-catalogue ranking over every game the player does
        not already own.
      </p>

      {test && (
        <div className="panel" style={{ marginBottom: 22 }}>
          <h3 style={{ marginTop: 0 }}>The served model</h3>
          {Object.entries(test)
            .filter(([, v]) => typeof v === "number")
            .map(([name, value]) => (
              <div className="abar" key={name}>
                <div>
                  <span className="label">{name}</span>
                  <span className="track">
                    <span
                      className="fill"
                      style={{ width: `${Math.min(value, 1) * 100}%`, background: "var(--accent)" }}
                    />
                  </span>
                </div>
                <span className="val">{value.toFixed(4)}</span>
              </div>
            ))}
        </div>
      )}

      {missing.length >= TOTAL ? (
        <p className="empty">
          No figures in this build. They are copied from <code>results/</code> by{" "}
          <code>frontend/sync-assets.mjs</code> when the evaluation work is present in the
          checkout.
        </p>
      ) : (
        groups.map((group) => (
          <div key={group.title} style={{ marginBottom: 34 }}>
            <h3>{group.title}</h3>
            <p className="hint" style={{ marginTop: -6 }}>
              {group.blurb}
            </p>
            {group.figures.map((f) => (
              <figure key={f.file} style={{ margin: "0 0 26px" }}>
                <img
                  src={`${import.meta.env.BASE_URL}results/${f.file}`}
                  alt={f.caption}
                  loading="lazy"
                  onError={() => hide(f.file)}
                  style={{ maxWidth: "100%", background: "#fff", borderRadius: 6 }}
                />
                <figcaption className="hint" style={{ marginTop: 6 }}>
                  {f.caption}
                </figcaption>
              </figure>
            ))}
          </div>
        ))
      )}
    </section>
  );
}
