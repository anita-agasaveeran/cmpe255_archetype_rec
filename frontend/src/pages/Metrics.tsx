import { useEffect, useState } from "react";
import { api } from "../api";

/**
 * Part C owns the figures. They are copied into public/results at build time, so this
 * page shows whatever is there and says so plainly when nothing is yet.
 */
const FIGURES = [
  { file: "model_comparison.png", caption: "Model comparison across recall, nDCG and hit rate." },
  { file: "training_curve.png", caption: "LightGCN training, with the early-stopping epoch marked." },
  { file: "metric_vs_k.png", caption: "Each metric against K." },
  { file: "coverage.png", caption: "Catalogue coverage and popularity bias." },
  { file: "archetype_variance.png", caption: "Variance explained against the number of archetypes." },
  { file: "archetype_scatter.png", caption: "Players plotted with the archetypes as corners." },
];

export default function Metrics() {
  const [model, setModel] = useState<Record<string, unknown> | null>(null);
  const [present, setPresent] = useState<string[]>([]);

  useEffect(() => {
    api.model().then(setModel).catch(() => setModel(null));
    Promise.all(
      FIGURES.map((f) =>
        fetch(`${import.meta.env.BASE_URL}results/${f.file}`, { method: "HEAD" })
          .then((r) => (r.ok ? f.file : null))
          .catch(() => null),
      ),
    ).then((found) => setPresent(found.filter(Boolean) as string[]));
  }, []);

  const test = (model?.test ?? null) as Record<string, number> | null;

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
                    <span className="fill" style={{ width: `${Math.min(value, 1) * 100}%`, background: "var(--accent)" }} />
                  </span>
                </div>
                <span className="val">{value.toFixed(4)}</span>
              </div>
            ))}
        </div>
      )}

      {present.length === 0 ? (
        <p className="empty">
          No figures yet. Part C writes them to <code>results/</code>; copy them into{" "}
          <code>frontend/public/results/</code> and they appear here.
        </p>
      ) : (
        FIGURES.filter((f) => present.includes(f.file)).map((f) => (
          <figure key={f.file} style={{ margin: "0 0 26px" }}>
            <img src={`${import.meta.env.BASE_URL}results/${f.file}`} alt={f.caption} style={{ maxWidth: "100%" }} />
            <figcaption className="hint" style={{ marginTop: 6 }}>{f.caption}</figcaption>
          </figure>
        ))
      )}
    </section>
  );
}
