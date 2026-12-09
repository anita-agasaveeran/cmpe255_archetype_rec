# Dataset Card — UCSD Steam Dataset (Australian Users)

**Owner:** Salih Eren Yüzbaşıoğlu (Part A — Data and methodology, CMPE 255)

## 1. Overview & Provenance
- **Dataset name:** UCSD Steam Video Games Dataset (Australian Users)
- **Curators:** Julian McAuley's Lab, UC San Diego ([dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data))
- **Primary citations:**
  - W. Kang and J. McAuley, *"Self-Attentive Sequential Recommendation,"* ICDM 2018.
  - M. Wan and J. McAuley, *"Item Recommendation on Monotonic Behavior Chains,"* RecSys 2018.
  - A. Pathak, K. Gupta, and J. McAuley, *"Generating and Personalizing Bundle Recommendations on Steam,"* SIGIR 2017.
- **Files used (~77 MB compressed):**
  - `australian_users_items.json.gz` — ~88k raw Steam user profiles (70,912 non-empty libraries) with owned games and total/recent playtime.
  - `steam_games.json.gz` — ~32k Steam catalogue entries with title, genres, user-contributed tags, developer, price, and release date.

## 2. Schema
| Table | Key Columns | Type / Notes |
|---|---|---|
| `interactions` | `user_id`, `item_id`, `playtime_forever`, `playtime_2weeks` | String IDs; playtime in integer minutes; **no purchase timestamps** |
| `items` | `item_id`, `title`, `genres`, `tags`, `developer`, `price`, `release_date` | Multi-label lists for `genres` and `tags`; `price` nullable (free-to-play / missing) |

## 3. Cleaning & Final Split Statistics
| Step | Users | Games | Interactions | Rationale |
|---|---:|---:|---:|---|
| Raw deduplicated libraries | 70,912 | 10,978 | 5,153,209 | Deduplicate `(user_id, item_id)` |
| Bot-like outlier removal (1%) | 70,197 | 10,768 | 5,056,780 | Removes 715 anomalous accounts (IsolationForest + `max_items=5000`) |
| Metadata join | 68,090 | 9,021 | 4,212,862 | Drops 1,747 games lacking metadata (17% of interactions); compared with KNN imputation in `impute.py` |
| Playtime $\ge 30$ minutes | 66,797 | 7,786 | 2,268,483 | Filters unplayed bundle/sale backlog |
| $k$-core (5u / 10g) | **56,391** | **4,800** | **2,234,249** | Final density **0.83%** (99.17% sparse) |

- **Per-user split (seed 42):** 1,611,806 train (70%) / 197,306 validation (10%) / 425,137 test (20%), with $\ge 1$ train game per user.
- **Cold-start split (`archetyperec/data/cold_start.py`):** Holds out 10% of entire users (50% `cold_query` / 50% `cold_target`) to evaluate unseen-user fold-in.

## 4. Known Limitations, Biases & Ethical Considerations
- **Geographic & temporal bias:** Collected from Australian Steam accounts (~2016–2017 snapshot); newer genres, modern indie waves, and regional preferences outside Australia are under-represented.
- **No timestamps:** Prevents chronological train/test evaluation; random per-user holdout assumes stationary preferences within a user's library.
- **Popularity & free-to-play skew:** Free-to-play games (e.g., TF2, CS:GO, Dota 2, Unturned) dominate raw ownership counts, requiring playtime filtering, centered archetypal analysis, and coverage tracking.
- **Privacy:** User IDs are opaque Steam identifiers/handles already published in the academic UCSD benchmark; no PII (real names, emails, payment info) is present or collected, and raw datasets are gitignored (`data/`).
