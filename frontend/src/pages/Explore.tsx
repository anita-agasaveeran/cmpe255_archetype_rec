import { useEffect, useState } from "react";
import { api, type ArchetypeInfo, type SimilarItem } from "../api";
import { colourOf } from "../archetypes";

/** The archetype directory, and a neighbour lookup for any game in the catalogue. */
export default function Explore() {
  const [archetypes, setArchetypes] = useState<ArchetypeInfo[] | null>(null);
  const [variance, setVariance] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [itemId, setItemId] = useState("");
  const [neighbours, setNeighbours] = useState<SimilarItem[] | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api
      .archetypes()
      .then((r) => { setArchetypes(r.archetypes); setVariance(r.variance_explained); })
      .catch((e: Error) => setError(e.message));
  }, []);

  async function findSimilar() {
    if (!itemId.trim()) return;
    setBusy(true);
    try {
      setNeighbours((await api.similar(itemId.trim(), 10)).items);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
      setNeighbours(null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h2>Archetypes and similar games</h2>
      <p className="hint">
        The archetypes come from the learned player vectors, not from genre labels. Each one is an
        extreme taste that real players sit between. The multiplier on each tag is its lift: how
        much more common it is among that archetype's top games than across the whole catalogue.
        {variance !== null && ` They account for ${(variance * 100).toFixed(1)}% of the variance.`}
      </p>

      {error && <div className="error">{error}</div>}

      {archetypes?.map((a, i) => (
        <article className="card" key={i} style={{ borderLeft: `3px solid ${colourOf(i)}` }}>
          <div className="top">
            <span className="rank" style={{ background: colourOf(i), color: "#0f1216" }}>{i + 1}</span>
            <div className="body">
              <div className="title">{a.label}</div>
              {a.top_tags && (
                <div className="meta">
                  {a.top_tags.slice(0, 6).map((t) => (
                    // lift is the interesting number: how much more common this tag is
                    // here than across the catalogue. 1x would mean the archetype says
                    // nothing about it.
                    <span className="tag" key={t.tag} title={`${Math.round(t.share * 100)}% of its top games`}>
                      {t.tag}
                      <em style={{ opacity: 0.6, fontStyle: "normal", marginLeft: 5 }}>
                        {t.lift.toFixed(1)}&times;
                      </em>
                    </span>
                  ))}
                </div>
              )}
              {a.top_items && (
                <div className="meta" style={{ marginTop: 6 }}>
                  {a.top_items.slice(0, 5).map((g) => g.title).join(" · ")}
                </div>
              )}
            </div>
          </div>
        </article>
      ))}

      <h3>Similar games</h3>
      <p className="hint">
        Neighbours in the learned item space: games whose vectors point the same way, which is not
        the same as sharing a genre tag.
      </p>
      <div className="row" style={{ maxWidth: 420 }}>
        <input
          type="text"
          placeholder="Steam app ID"
          value={itemId}
          onChange={(e) => setItemId(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && findSimilar()}
        />
        <button onClick={findSimilar} disabled={busy}>{busy ? "…" : "Find"}</button>
      </div>

      <div style={{ marginTop: 14 }}>
        {neighbours?.map((item, i) => (
          <article className="card" key={item.item_id}>
            <div className="top">
              <span className="rank">{i + 1}</span>
              <div className="body">
                <div className="title">{item.title}</div>
                {item.tags && (
                  <div className="meta">
                    {item.tags.slice(0, 4).map((t) => <span className="tag" key={t}>{t}</span>)}
                  </div>
                )}
              </div>
              <div className="right">
                <div className="score">{item.similarity.toFixed(2)}</div>
                <div className="score-cap">similarity</div>
              </div>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
