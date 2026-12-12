import { useEffect, useState } from "react";
import Markdown from "react-markdown";

/**
 * Renders the team's own documents rather than restating them, so the app cannot
 * drift from the report. The files are copied into public/docs at build time.
 */
const PAGES = [
  { file: "design_choices.md", label: "Design choices", owner: "Part B" },
  { file: "model_card.md", label: "Model card", owner: "Part B" },
  { file: "data_card.md", label: "Data card", owner: "Part A" },
  { file: "crisp-dm/01_business_understanding.md", label: "1 · Business understanding", owner: "Part A" },
  { file: "crisp-dm/02_data_understanding.md", label: "2 · Data understanding", owner: "Part A" },
  { file: "crisp-dm/03_data_preparation.md", label: "3 · Data preparation", owner: "Part A" },
  { file: "crisp-dm/04_modeling.md", label: "4 · Modeling", owner: "Part A" },
  { file: "crisp-dm/05_evaluation.md", label: "5 · Evaluation", owner: "Part A" },
  { file: "crisp-dm/06_deployment.md", label: "6 · Deployment", owner: "Part D" },
];

export default function About() {
  const [current, setCurrent] = useState(PAGES[0].file);
  const [text, setText] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);

  useEffect(() => {
    setText(null);
    setMissing(false);
    fetch(`${import.meta.env.BASE_URL}docs/${current}`)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error("missing"))))
      .then(setText)
      .catch(() => setMissing(true));
  }, [current]);

  return (
    <section>
      <h2>How it works</h2>
      <p className="hint">
        These are the project's own documents, served as written, so what the app claims and what
        the report claims cannot drift apart.
      </p>

      <div className="chips" style={{ marginBottom: 22 }}>
        {PAGES.map((p) => (
          <button
            key={p.file}
            className={`chip${current === p.file ? "" : ""}`}
            style={current === p.file ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            onClick={() => setCurrent(p.file)}
          >
            {p.label}
            <span style={{ opacity: 0.55, marginLeft: 6 }}>{p.owner}</span>
          </button>
        ))}
      </div>

      {missing && (
        <p className="empty">
          <code>docs/{current}</code> was not copied into the build. Run{" "}
          <code>npm run sync-docs</code> from <code>frontend/</code>.
        </p>
      )}
      {text && <div className="prose"><Markdown>{text}</Markdown></div>}
    </section>
  );
}
