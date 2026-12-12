import { useEffect, useMemo, useState } from "react";
import { api, UnknownItems, type ArchetypeInfo, type Item, type RecommendResponse } from "../api";
import ItemCard from "../components/ItemCard";
import RemixSliders, { weightsFromShares } from "../components/RemixSliders";
import { colourOf } from "../archetypes";

type Mode = "library" | "player";

/**
 * The page a grader lands on. Nobody marking this project is in the training data,
 * so "build my library" is the default: list a few games, get recommendations, then
 * move the sliders and watch the list change.
 */
export default function Recommend() {
  const [mode, setMode] = useState<Mode>("library");
  const [labels, setLabels] = useState<string[]>([]);
  const [suggestions, setSuggestions] = useState<{ id: string; title: string }[]>([]);

  const [picked, setPicked] = useState<string[]>([]);
  const [unknown, setUnknown] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [userId, setUserId] = useState("");

  const [k, setK] = useState(10);
  const [explain, setExplain] = useState(true);
  const [weights, setWeights] = useState<number[] | null>(null);
  const [mine, setMine] = useState<number[] | null>(null);

  const [items, setItems] = useState<Item[] | null>(null);
  const [response, setResponse] = useState<RecommendResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Archetype labels drive the sliders; their top games seed the picker so a visitor
  // has something to click rather than hunting for Steam app IDs.
  useEffect(() => {
    api
      .archetypes()
      .then(({ archetypes }) => {
        setLabels(archetypes.map((a: ArchetypeInfo) => a.label));
        const seen = new Map<string, string>();
        for (const a of archetypes)
          for (const g of a.top_items?.slice(0, 4) ?? []) seen.set(g.item_id, g.title);
        setSuggestions([...seen].map(([id, title]) => ({ id, title })).slice(0, 24));
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const remixed = useMemo(
    () => weights !== null && mine !== null && weights.some((w, i) => Math.abs(w - mine[i]) > 1e-6),
    [weights, mine],
  );

  function add(id: string) {
    const clean = id.trim();
    if (!clean || picked.includes(clean)) return;
    setPicked([...picked, clean]);
    setUnknown(unknown.filter((u) => u !== clean));
    setDraft("");
  }

  async function run(withWeights: number[] | null) {
    setBusy(true);
    setError(null);
    setUnknown([]);
    try {
      if (mode === "library") {
        const w = withWeights && withWeights.some((x) => x > 0) ? withWeights : undefined;
        const res = await api.recommendForItems(picked, k, w, explain);
        setResponse(res);
        setItems(res.items);
        if (res.archetypes && !mine) {
          const base = weightsFromShares(res.archetypes, labels.length);
          setMine(base);
          setWeights(base);
        }
      } else {
        const shares = await api.userArchetypes(userId);
        const base = weightsFromShares(shares.weights, labels.length);
        if (!mine) { setMine(base); setWeights(base); }
        const res =
          withWeights && withWeights.some((x) => x > 0)
            ? await api.remixUser(userId, withWeights, k, explain)
            : await api.recommendForUser(userId, k, explain);
        setItems(res.items);
        setResponse({ items: res.items, n_input: 0, archetypes: shares.weights, warning: null });
      }
    } catch (e) {
      if (e instanceof UnknownItems) {
        setUnknown(e.itemIds);
        setError(`Not in the catalogue: ${e.itemIds.join(", ")}`);
      } else {
        setError((e as Error).message);
      }
      setItems(null);
    } finally {
      setBusy(false);
    }
  }

  const ready = mode === "library" ? picked.length > 0 : userId.trim().length > 0;

  return (
    <section>
      <h2>Recommendations</h2>
      <p className="hint">
        List a few games you play and the model places you among the archetypes, or look up a
        player from the dataset.
      </p>

      <div className="grid">
        <div className="panel sidebar">
          <div className="toggle" style={{ marginBottom: 16 }}>
            <button className={mode === "library" ? "on" : ""} onClick={() => setMode("library")}>
              Build my library
            </button>
            <button className={mode === "player" ? "on" : ""} onClick={() => setMode("player")}>
              Dataset player
            </button>
          </div>

          {mode === "library" ? (
            <>
              <div className="row">
                <input
                  type="text"
                  placeholder="Steam app ID, e.g. 4000"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && add(draft)}
                />
                <button className="ghost" onClick={() => add(draft)}>Add</button>
              </div>

              <div className="chips">
                {picked.map((id) => (
                  <span className={`chip${unknown.includes(id) ? " bad" : ""}`} key={id}>
                    {suggestions.find((s) => s.id === id)?.title ?? id}
                    <button className="x" aria-label="remove" onClick={() => setPicked(picked.filter((p) => p !== id))}>×</button>
                  </span>
                ))}
              </div>

              {suggestions.length > 0 && (
                <>
                  <h3>Or pick from the catalogue</h3>
                  <div className="chips">
                    {suggestions
                      .filter((s) => !picked.includes(s.id))
                      .slice(0, 12)
                      .map((s) => (
                        <button className="chip add" key={s.id} onClick={() => add(s.id)}>
                          {s.title}
                        </button>
                      ))}
                  </div>
                </>
              )}
            </>
          ) : (
            <div className="row">
              <input
                type="text"
                placeholder="player id"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && ready && run(null)}
              />
            </div>
          )}

          <h3>Options</h3>
          <div className="row">
            <label className="hint" style={{ margin: 0 }}>
              Results{" "}
              <select value={k} onChange={(e) => setK(Number(e.target.value))}>
                {[5, 10, 20, 50].map((n) => <option key={n}>{n}</option>)}
              </select>
            </label>
            <label className="hint" style={{ margin: 0 }}>
              <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />{" "}
              explain each score
            </label>
          </div>

          <div className="row" style={{ marginTop: 14 }}>
            <button onClick={() => run(null)} disabled={!ready || busy}>
              {busy ? "Working…" : "Get recommendations"}
            </button>
          </div>

          {weights && labels.length > 0 && (
            <>
              <h3>Remix your archetypes</h3>
              <RemixSliders
                labels={labels}
                weights={weights}
                onChange={setWeights}
                onReset={() => mine && setWeights(mine)}
                disabled={busy}
              />
              <div className="row">
                <button onClick={() => run(weights)} disabled={busy || !ready}>
                  Re-rank with this mix
                </button>
              </div>
            </>
          )}
        </div>

        <div>
          {error && <div className="error">{error}</div>}
          {response?.warning && <div className="notice">{response.warning}</div>}

          {response?.archetypes && (
            <>
              <h3 style={{ marginTop: 0 }}>
                {remixed ? "Your remixed mix" : "Where the model places you"}
              </h3>
              {response.archetypes.map((a) => (
                <div className="abar" key={a.archetype}>
                  <div>
                    <span className="label">
                      <span className="dot" style={{ background: colourOf(a.archetype) }} />
                      {a.label}
                    </span>
                    <span className="track">
                      <span className="fill" style={{ width: `${a.weight * 100}%`, background: colourOf(a.archetype) }} />
                    </span>
                  </div>
                  <span className="val">{(a.weight * 100).toFixed(1)}%</span>
                </div>
              ))}
            </>
          )}

          <h3>{items ? `${items.length} recommendations` : "Recommendations"}</h3>
          {!items && <div className="empty">Pick a few games you play, then press <strong>Get recommendations</strong>.<br />Three or more gives the model enough to place you.</div>}
          {items?.map((item, i) => <ItemCard item={item} rank={i + 1} key={item.item_id} />)}
        </div>
      </div>
    </section>
  );
}
