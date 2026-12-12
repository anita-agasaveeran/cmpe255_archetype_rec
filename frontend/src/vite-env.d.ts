/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the recommender API. Unset in development: Vite proxies /api to :8000. */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
