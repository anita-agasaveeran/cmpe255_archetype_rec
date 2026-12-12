// One place for every call to the recommender. Dev goes through Vite's /api proxy;
// a deployed build talks to the Lambda function URL in VITE_API_BASE.
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

export interface Item {
  item_id: string;
  title: string;
  genres?: string[];
  tags?: string[];
  price?: number | null;
  score: number;
  explanation?: Explanation;
}

/** /items/{id}/similar returns neighbours scored by cosine similarity, not by the
 *  ranking score used elsewhere. Separate type so the difference cannot be missed. */
export interface SimilarItem {
  item_id: string;
  title: string;
  genres?: string[];
  tags?: string[];
  price?: number | null;
  similarity: number;
}

export interface ArchetypeShare {
  archetype: number;
  label: string;
  weight: number;
  contribution?: number;
}

export interface Explanation {
  average_player: number;
  archetypes: ArchetypeShare[];
  other: number;
  main_archetype: number | null;
}

export interface RecommendResponse {
  items: Item[];
  n_input: number;
  archetypes: ArchetypeShare[] | null;
  warning: string | null;
}

export interface Health {
  status: string;
  users: number;
  items: number;
  archetypes: number;
}

/** A tag that is over-represented in an archetype's top games. */
export interface ArchetypeTag {
  tag: string;
  /** share of the archetype's top games carrying this tag */
  share: number;
  /** how many times more common than in the catalogue at large */
  lift: number;
}

export interface ArchetypeInfo {
  archetype: number;
  label: string;
  share_dominant?: number;
  mean_weight?: number;
  top_items?: { item_id: string; title: string; item_index?: number }[];
  top_tags?: ArchetypeTag[];
}

/** An error carrying the game IDs the catalogue did not recognise. */
export class UnknownItems extends Error {
  constructor(public itemIds: string[]) {
    super(`unknown games: ${itemIds.join(", ")}`);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (res.ok) return res.json() as Promise<T>;

  let detail: unknown;
  try {
    detail = (await res.json()).detail;
  } catch {
    detail = res.statusText;
  }
  // The API returns the offending IDs as a list so the picker can highlight them.
  if (res.status === 404 && detail && typeof detail === "object" && "item_ids" in detail) {
    throw new UnknownItems((detail as { item_ids: string[] }).item_ids);
  }
  throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
}

/**
 * Poll /health until it answers.
 *
 * Inference runs on Lambda, which scales to zero. The first request after about
 * fifteen minutes idle pays a cold start: the container boots and pulls the saved run
 * from S3, which takes ten to twenty seconds. Without this the app would show "API
 * unreachable" during a perfectly normal wake-up, and a visitor would conclude it is
 * broken and leave.
 */
export async function waitForApi(
  onWaiting: (seconds: number) => void,
  timeoutMs = 60_000,
): Promise<Health> {
  const started = Date.now();
  let attempt = 0;
  for (;;) {
    try {
      return await request<Health>("/health");
    } catch (e) {
      const waited = Date.now() - started;
      if (waited > timeoutMs) throw e;
      attempt += 1;
      onWaiting(Math.round(waited / 1000));
      // 0.5s, 1s, 2s, 4s, then every 4s.
      await new Promise((r) => setTimeout(r, Math.min(500 * 2 ** (attempt - 1), 4000)));
    }
  }
}

export const api = {
  health: () => request<Health>("/health"),

  model: () => request<Record<string, unknown>>("/model"),

  archetypes: () =>
    request<{ variance_explained: number; archetypes: ArchetypeInfo[] }>("/archetypes"),

  /** "Build my library": recommendations for a visitor who is not in the dataset. */
  recommendForItems: (itemIds: string[], k = 10, weights?: number[], explain = false) =>
    request<RecommendResponse>("/recommend", {
      method: "POST",
      body: JSON.stringify({ item_ids: itemIds, k, weights: weights ?? null, explain }),
    }),

  recommendForUser: (userId: string, k = 10, explain = false) =>
    request<{ user_id: string; items: Item[] }>(
      `/users/${encodeURIComponent(userId)}/recommendations?k=${k}&explain=${explain}`,
    ),

  userArchetypes: (userId: string) =>
    request<{ user_id: string; weights: ArchetypeShare[] }>(
      `/users/${encodeURIComponent(userId)}/archetypes`,
    ),

  remixUser: (userId: string, weights: number[], k = 10, explain = false) =>
    request<{ user_id: string; items: Item[] }>(
      `/users/${encodeURIComponent(userId)}/remix`,
      { method: "POST", body: JSON.stringify({ weights, k, explain }) },
    ),

  similar: (itemId: string, k = 10) =>
    request<{ item_id: string; items: SimilarItem[] }>(
      `/items/${encodeURIComponent(itemId)}/similar?k=${k}`,
    ),
};
