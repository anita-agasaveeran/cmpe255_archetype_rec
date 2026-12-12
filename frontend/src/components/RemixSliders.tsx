import type { ArchetypeShare } from "../api";
import { colourOf } from "../archetypes";

/**
 * One slider per archetype, each carrying that archetype's colour so it reads as the
 * same thing as the bar in the profile and the contribution in an explanation.
 *
 * The percentage shown is the normalised value the API will receive, not the raw slider
 * position, so what is on screen is what gets sent.
 */
export default function RemixSliders({
  labels, weights, onChange, onReset, disabled,
}: {
  labels: string[];
  weights: number[];
  onChange: (next: number[]) => void;
  onReset: () => void;
  disabled?: boolean;
}) {
  const total = weights.reduce((a, b) => a + b, 0);

  return (
    <div>
      {labels.map((label, i) => (
        <div className="slider" key={label} style={{ ["--arch" as string]: colourOf(i) }}>
          <div className="head">
            <span className="name">
              <span className="dot" style={{ background: colourOf(i), width: 9, height: 9, borderRadius: 3 }} />
              {label}
            </span>
            <span className="pct">{total > 0 ? `${Math.round((weights[i] / total) * 100)}%` : "—"}</span>
          </div>
          <input
            type="range" min={0} max={1} step={0.01} value={weights[i]} disabled={disabled}
            aria-label={label}
            onChange={(ev) => {
              const next = [...weights];
              next[i] = Number(ev.target.value);
              onChange(next);
            }}
          />
        </div>
      ))}

      <div className="row" style={{ marginTop: 13 }}>
        <button className="ghost" onClick={onReset} disabled={disabled}>Reset to my mix</button>
      </div>
      {total === 0 && <p className="hint" style={{ marginTop: 9, marginBottom: 0 }}>Every weight is zero — raise at least one.</p>}
    </div>
  );
}

export function weightsFromShares(shares: ArchetypeShare[], k: number): number[] {
  const out = new Array(k).fill(0);
  for (const s of shares) out[s.archetype] = s.weight;
  return out;
}
