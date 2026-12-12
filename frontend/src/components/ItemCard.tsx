import type { Item } from "../api";
import { colourOf } from "../archetypes";

function priceTag(p?: number | null) {
  if (p === null || p === undefined) return null;
  return p === 0 ? <span className="tag free">Free</span> : <span className="tag">${p.toFixed(2)}</span>;
}

/**
 * One recommendation.
 *
 * The score's composition is drawn twice: once as a single stacked bar that needs no
 * expanding, and once in full behind the disclosure. The parts reconstruct the score
 * exactly, so the panel shows the arithmetic rather than asking for trust.
 */
export default function ItemCard({ item, rank }: { item: Item; rank: number }) {
  const e = item.explanation;
  const main = e?.archetypes[0];

  // Widths for the one-line composition bar: absolute shares of the total magnitude.
  const parts = e
    ? [
        { key: "avg", value: Math.abs(e.average_player), colour: "#4a5563" },
        ...e.archetypes
          .filter((a) => (a.contribution ?? 0) > 0)
          .map((a) => ({ key: `a${a.archetype}`, value: a.contribution ?? 0, colour: colourOf(a.archetype) })),
        { key: "other", value: Math.abs(e.other), colour: "#333b46" },
      ]
    : [];
  const total = parts.reduce((s, p) => s + p.value, 0) || 1;

  const scale = e
    ? Math.max(
        Math.abs(e.average_player),
        Math.abs(e.other),
        ...e.archetypes.map((a) => Math.abs(a.contribution ?? 0)),
        1e-9,
      )
    : 1;

  const contribution = (name: string, value: number, colour: string) => (
    <div className="contrib" key={name}>
      <span className="name">
        <span className="dot" style={{ background: colour }} />
        {name}
      </span>
      <span className="track">
        <span
          className="fill"
          style={{
            background: colour,
            width: `${(Math.abs(value) / scale) * 50}%`,
            left: value < 0 ? `${50 - (Math.abs(value) / scale) * 50}%` : "50%",
            opacity: value < 0 ? 0.45 : 1,
          }}
        />
      </span>
      <span className="val">{value >= 0 ? "+" : "−"}{Math.abs(value).toFixed(3)}</span>
    </div>
  );

  return (
    <article className="card">
      <div className="top">
        <span className="rank">{rank}</span>
        <div className="body">
          <div className="title">{item.title}</div>
          <div className="meta">
            {priceTag(item.price)}
            {item.tags?.slice(0, 3).map((t) => <span className="tag" key={t}>{t}</span>)}
            {item.genres?.slice(0, 2).join(" · ")}
          </div>

          {main && e?.main_archetype !== null && (
            <div className="because">
              <span className="dot" style={{ background: colourOf(main.archetype) }} />
              mostly your <strong style={{ color: colourOf(main.archetype), fontWeight: 560 }}>{main.label}</strong> side
            </div>
          )}

          {e && (
            <div className="stack" title="what the score is made of">
              {parts.map((p) => (
                <span key={p.key} style={{ background: p.colour, width: `${(p.value / total) * 100}%` }} />
              ))}
            </div>
          )}
        </div>
        <div className="right">
          <div className="score">{item.score.toFixed(2)}</div>
          <div className="score-cap">score</div>
        </div>
      </div>

      {e && (
        <details>
          <summary>Why this game?</summary>
          <div style={{ marginTop: 11 }}>
            {contribution("Average player", e.average_player, "#4a5563")}
            {e.archetypes.map((a) => contribution(a.label, a.contribution ?? 0, colourOf(a.archetype)))}
            {contribution("Everything else", e.other, "#333b46")}
            <div className="sums">
              {e.average_player.toFixed(3)} + {e.archetypes.reduce((s, a) => s + (a.contribution ?? 0), 0).toFixed(3)}{" "}
              + {e.other.toFixed(3)} = {item.score.toFixed(3)} — the parts reconstruct the score exactly.
            </div>
          </div>
        </details>
      )}
    </article>
  );
}
