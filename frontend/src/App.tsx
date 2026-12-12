import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { useEffect, useState } from "react";
import { api, type Health } from "./api";
import Recommend from "./pages/Recommend";
import Explore from "./pages/Explore";
import Metrics from "./pages/Metrics";
import About from "./pages/About";

/** The banner doubles as the first thing to check when a demo misbehaves. */
function Status() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <span className="status bad">API unreachable — {error}</span>;
  if (!health) return <span className="status">connecting…</span>;
  return (
    <span className="status ok">
      {health.users.toLocaleString()} players · {health.items.toLocaleString()} games ·{" "}
      {health.archetypes} archetypes
    </span>
  );
}

export default function App() {
  return (
    <div className="app">
      <header>
        <div className="brand">
          <h1>ArchetypeRec</h1>
          <p>Steam recommendations, explained by player archetypes.</p>
        </div>
        <Status />
      </header>

      <nav>
        <NavLink to="/recommend">Recommend</NavLink>
        <NavLink to="/explore">Archetypes &amp; similar games</NavLink>
        <NavLink to="/metrics">Metrics</NavLink>
        <NavLink to="/about">How it works</NavLink>
      </nav>

      <main>
        <Routes>
          <Route path="/" element={<Navigate to="/recommend" replace />} />
          <Route path="/recommend" element={<Recommend />} />
          <Route path="/explore" element={<Explore />} />
          <Route path="/metrics" element={<Metrics />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </main>

      <footer>
        CMPE 255 term project · San José State University · the served model is LightGCN with
        archetypal analysis; EASE scores higher but cannot explain itself.
      </footer>
    </div>
  );
}
