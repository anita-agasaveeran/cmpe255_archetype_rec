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

export interface ArchetypeInfo {
  label: string;
  top_items?: { item_id: string; title: string }[];
  top_tags?: string[];
  [k: string]: unknown;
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
    request<{ item_id: string; items: Item[] }>(
      `/items/${encodeURIComponent(itemId)}/similar?k=${k}`,
    ),
};
