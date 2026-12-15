# Conversational Movie Assistant (POC)

A FastAPI REST API that answers natural-language questions about movies (e.g., *"recommend action movies from 2010"*, *"tell me about Inception"*, *"movies directed by Nolan"*) by combining deterministic SQLite retrieval over the TMDB 5000 dataset with LLM-generated conversational responses grounded strictly in the retrieved database rows.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|                               FastAPI Layer                                 |
|  app/main.py (lifespan, request-ID logging middleware, JSON error handlers) |
|  app/api/routes.py (/, /chat, /movies/search, /movies/hybrid, /movies/{id}, /genres, /health) |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                        Orchestration (ChatService)                          |
|  app/services/chat_service.py                                               |
|   - Bounded in-memory session history (follow-up pronoun resolution)        |
|   - Compact context formatting + strict grounding prompt                    |
|   - Deterministic template fallback when the LLM is unavailable             |
+-------+------------------------------+------------------------------+-------+
        |                              |                              |
        v                              v                              v
+-------------------+      +-----------------------+      +-------------------+
|   Intent Parser   |      |  SQL + Hybrid Search  |      |    LLM Client     |
| intent_parser.py  |      | retriever.py          |      |   llm_client.py   |
| - Regex & DB      |      | hybrid_search.py      |      | - Abstract base   |
|   genre vocab     |      | - Static ?-bound SQL  |      | - OllamaClient    |
| - Bare-title/typo |      | - MiniLM embeddings + |      | - OpenAIClient    |
| - Strict JSON LLM |      |   lexical + RRF       |      | - Backoff retries |
+-------------------+      +-----------+-----------+      +-------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                         Local SQLite (data/movies.db)                       |
|  movies | genres | movie_genres | ratings | movie_embeddings (float32 BLOB) |
+-----------------------------------------------------------------------------+
```

### Project Structure

```text
├── app/
│   ├── api/routes.py             # HTTP endpoints + Depends() wiring
│   ├── db/
│   │   ├── connection.py         # sqlite3 connections (Row factory, FK pragma)
│   │   └── schema.py             # Normalized 5-table DDL (incl. movie_embeddings)
│   ├── ingestion/load_data.py    # Idempotent TMDB 5000 CSV loader
│   ├── models/schemas.py         # Pydantic v2 request/response/domain models
│   ├── services/
│   │   ├── chat_service.py       # Pipeline orchestration + grounding + fallback
│   │   ├── hybrid_search.py      # Dense MiniLM embeddings + lexical + RRF
│   │   ├── intent_parser.py      # Rule-based + bare-title + LLM JSON parser
│   │   ├── llm_client.py         # LLMClient ABC, OllamaClient, OpenAIClient
│   │   └── retriever.py          # Parameterized SQL retrieval functions
│   ├── static/index.html         # Single-page test console served at GET /
│   ├── config.py                 # pydantic-settings environment config
│   └── main.py                   # FastAPI app factory, middleware, error handlers
├── tests/                        # Unit + FastAPI integration tests (mocked LLM)
├── .env.example                  # Sample environment configuration
├── .gitignore                    # Excludes .env, data/, *.db, *.csv, .venv/
├── pytest.ini                    # Pytest discovery & defaults
└── requirements.txt              # Pinned Python dependencies
```

---

## Setup & Running Locally

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```

### 3. Download the TMDB 5000 dataset

Download the dataset from Kaggle: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata  
Place both extracted CSV files inside `data/`:
- `data/tmdb_5000_movies.csv`
- `data/tmdb_5000_credits.csv`

### 4. Run database ingestion

```bash
python -m app.ingestion.load_data \
  --movies data/tmdb_5000_movies.csv \
  --credits data/tmdb_5000_credits.csv
```

This creates `data/movies.db`, merges the CSVs on movie ID, parses the `genres`, `cast` (top 5 billed), and `crew` (`Director`) JSON columns, extracts `year` from `release_date`, and logs row counts. The script uses SQLite `ON CONFLICT ... DO UPDATE` upserts and is safe to re-run.

### 4b. Build semantic embeddings for hybrid search (optional, recommended)

```bash
python -m app.services.hybrid_search
```

This computes L2-normalized `all-MiniLM-L6-v2` embeddings for all movies in `data/movies.db` and stores them in `movie_embeddings`. (If skipped, hybrid search degrades safely to lexical + rating RRF.)

### 5. Start an LLM provider

- **Option A — Local Ollama (default):**
  ```bash
  ollama pull llama3.2
  ollama serve
  ```
- **Option B — OpenAI API:**
  Set the following in `.env`:
  ```env
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sk-your-key-here
  OPENAI_MODEL=gpt-4o-mini
  ```

*(Note: Even if no LLM server is running, the API still responds to `/chat` using its deterministic template-based fallback whenever SQLite returns matching records.)*

### 6. Start the API server

```bash
uvicorn app.main:app --reload
```

- Test Console UI: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### 7. Run the test suite

```bash
pytest -v
```

All unit and FastAPI integration tests run against temporary/in-memory SQLite databases with mocked LLM clients (no external network or Ollama daemon required).

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `Conversational Movie Assistant` | FastAPI application title shown in OpenAPI `/docs` |
| `LOG_LEVEL` | `INFO` | Root logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `DATABASE_PATH` | `data/movies.db` | Path to the SQLite database file |
| `LLM_PROVIDER` | `ollama` | Active LLM backend (`ollama` or `openai`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL for the local Ollama HTTP server |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model tag used for chat completions |
| `OPENAI_API_KEY` | *(unset)* | OpenAI API secret key (required only when `LLM_PROVIDER=openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI Chat Completions model name |
| `LLM_TIMEOUT_SECONDS` | `30.0` | HTTP/SDK timeout per LLM request attempt |
| `MAX_RETRIEVED_MOVIES` | `5` | Maximum number of SQLite rows passed into LLM context (`1`–`50`) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `sentence-transformers` model used for dense semantic embeddings |
| `SEMANTIC_MIN_SCORE` | `0.30` | Cosine similarity floor before answering `unknown` queries via hybrid search |

---

## API Endpoints & Sample Payloads

### `POST /chat`

Accepts `{ "message": "...", "session_id": "..." }` (`message` 1–500 chars, non-blank; `session_id` optional) and returns `{ "answer", "intent", "entities", "movies_used", "provider", "used_fallback", "session_id" }`.

#### Sample requests & responses by intent type

1. **`recommend_movies`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "recommend action movies from 2010", "session_id": "demo-1"}'
   ```
   ```json
   {
     "answer": "From 2010, I recommend Inception (8.3/10), an Action and Science Fiction thriller directed by Christopher Nolan starring Leonardo DiCaprio.",
     "intent": "recommend_movies",
     "entities": {
       "title": null,
       "genres": ["Action"],
       "year": 2010,
       "year_range": null,
       "director": null,
       "actor": null,
       "min_rating": null
     },
     "movies_used": [
       {
         "id": 27205,
         "title": "Inception",
         "year": 2010,
         "overview": "Cobb, a skilled thief who commits corporate espionage by infiltrating the subconscious...",
         "director": "Christopher Nolan",
         "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page", "Tom Hardy", "Ken Watanabe"],
         "runtime": 148,
         "release_date": "2010-07-15",
         "genres": ["Action", "Science Fiction", "Adventure"],
         "vote_average": 8.3,
         "vote_count": 13752
       }
     ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": "demo-1"
   }
   ```

2. **`movie_details`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "tell me about Inception"}'
   ```
   ```json
   {
     "answer": "Inception (2010) is a 148-minute Action/Sci-Fi film directed by Christopher Nolan and starring Leonardo DiCaprio, rated 8.3/10 across 13,752 votes.",
     "intent": "movie_details",
     "entities": {
       "title": "Inception",
       "genres": [],
       "year": null,
       "year_range": null,
       "director": null,
       "actor": null,
       "min_rating": null
     },
     "movies_used": [ { "id": 27205, "title": "Inception", "year": 2010, "...": "..." } ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

3. **`search_by_director`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "movies directed by Christopher Nolan"}'
   ```
   ```json
   {
     "answer": "Christopher Nolan directed The Dark Knight (2008, 8.5/10), Interstellar (2014, 8.4/10), and Inception (2010, 8.3/10).",
     "intent": "search_by_director",
     "entities": {
       "title": null,
       "genres": [],
       "year": null,
       "year_range": null,
       "director": "Christopher Nolan",
       "actor": null,
       "min_rating": null
     },
     "movies_used": [ { "id": 155, "title": "The Dark Knight", "...": "..." } ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

4. **`search_by_actor`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "movies starring Leonardo DiCaprio from the 2000s"}'
   ```
   ```json
   {
     "answer": "Leonardo DiCaprio starred in The Departed (2006) and Catch Me If You Can (2002) from the 2000s.",
     "intent": "search_by_actor",
     "entities": {
       "title": null,
       "genres": [],
       "year": null,
       "year_range": [2000, 2009],
       "director": null,
       "actor": "Leonardo DiCaprio",
       "min_rating": null
     },
     "movies_used": [ { "id": 1422, "title": "The Departed", "...": "..." } ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

5. **`top_rated`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "top rated sci-fi movies"}'
   ```
   ```json
   {
     "answer": "Top-rated Science Fiction movies in the database include Interstellar (2014, 8.4/10) and Inception (2010, 8.3/10).",
     "intent": "top_rated",
     "entities": {
       "title": null,
       "genres": ["Science Fiction"],
       "year": null,
       "year_range": null,
       "director": null,
       "actor": null,
       "min_rating": null
     },
     "movies_used": [ { "id": 157336, "title": "Interstellar", "...": "..." } ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

6. **`similar_movies`**
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "movies similar to Inception"}'
   ```
   ```json
   {
     "answer": "If you liked Inception, you might enjoy The Dark Knight (2008) or Interstellar (2014), which share genres and high viewer ratings.",
     "intent": "similar_movies",
     "entities": {
       "title": "Inception",
       "genres": [],
       "year": null,
       "year_range": null,
       "director": null,
       "actor": null,
       "min_rating": null
     },
     "movies_used": [ { "id": 155, "title": "The Dark Knight", "...": "..." } ],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

7. **`unknown`** (or no matching SQLite rows)
   ```bash
   curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "what is the weather today?"}'
   ```
   ```json
   {
     "answer": "I couldn't map that to a movie search in my database. Try asking about a movie title (e.g., 'tell me about Inception'), a director, an actor, genres, or release years.",
     "intent": "unknown",
     "entities": {
       "title": null,
       "genres": [],
       "year": null,
       "year_range": null,
       "director": null,
       "actor": null,
       "min_rating": null
     },
     "movies_used": [],
     "provider": "ollama",
     "used_fallback": false,
     "session_id": null
   }
   ```

---

### `GET /movies/search`

Query parameters: `title`, `genre`, `year`, `director`, `actor`, `limit` (1–50, default `10`). Returns `400` if no filter is supplied.

```bash
curl "http://127.0.0.1:8000/movies/search?genre=Action&year=2010&limit=3"
```
```json
{
  "count": 1,
  "movies": [
    {
      "id": 27205,
      "title": "Inception",
      "year": 2010,
      "director": "Christopher Nolan",
      "genres": ["Action", "Science Fiction", "Adventure"],
      "vote_average": 8.3,
      "vote_count": 13752
    }
  ]
}
```

### `GET /movies/hybrid`

Combines optional SQL metadata filters (`genre`, `year`, `director`, `actor`) with dense `all-MiniLM-L6-v2` cosine similarity and lexical overlap using Reciprocal Rank Fusion (RRF).

```bash
curl "http://127.0.0.1:8000/movies/hybrid?q=dreams+inside+dreams&limit=3"
```
```json
{
  "query": "dreams inside dreams",
  "count": 3,
  "results": [
    {
      "movie": { "id": 28902, "title": "In Dreams", "year": 1999, "...": "..." },
      "semantic_score": 0.4735,
      "lexical_score": 0.6667,
      "rrf_score": 0.029171
    }
  ]
}
```

### `GET /movies/{id}`

```bash
curl http://127.0.0.1:8000/movies/27205
```
Returns the single `MovieRecord` JSON object, or `404` if not found.

### `GET /genres`

```bash
curl http://127.0.0.1:8000/genres
```
```json
{
  "count": 3,
  "genres": ["Action", "Drama", "Science Fiction"]
}
```

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```
```json
{
  "status": "ok",
  "app": "ok",
  "database": { "ok": true, "detail": "SQLite connected (4803 movies loaded)" },
  "llm": { "ok": true, "detail": "Ollama reachable at http://localhost:11434 (model=llama3.2)" }
}
```

### Error Format (`400`, `404`, `422`, `502`, `500`)

All errors return a uniform envelope with the request ID from `X-Request-ID`:
```json
{
  "error": {
    "code": 404,
    "type": "not_found",
    "message": "Movie with id=999999 not found.",
    "request_id": "a1b2c3d4",
    "details": null
  }
}
```

---

## How Structured Data and the LLM Are Combined

Every `/chat` request runs through a four-stage retrieve-then-generate pipeline: **intent parsing -> SQL retrieval -> grounded prompt -> LLM response**. First, `intent_parser.py` maps the user's free-text question into a typed `ParsedQuery` containing a discrete intent and structured filters (title, canonical genres loaded from SQLite, year or decade range, director, actor, and minimum rating). Second, `retriever.py` translates that `ParsedQuery` into static, parameterized SQLite queries over the normalized TMDB tables, returning verified `MovieRecord` objects ordered by rating and vote count.

Next, `chat_service.py` serializes only those retrieved rows into a compact text block and pairs them with a strict system prompt instructing the model to answer conversationally using **only** the provided records and to never invent external facts. If SQLite returns zero rows, the service short-circuits with a deterministic "not found" reply instead of invoking the model. Separating deterministic retrieval from natural-language generation sharply reduces hallucination: the LLM never has to recall release dates, cast members, or ratings from parametric memory, and every claim in `answer` can be audited directly against `movies_used` in the JSON response.

---

## Design Decisions & Trade-Offs

- **Standard library `sqlite3` over SQLAlchemy:** With four small tables and read-heavy queries, parameterized raw SQL (`?` placeholders and the `(? IS NULL OR ...)` filter pattern) makes every `JOIN`, `EXISTS`, and index lookup explicit with zero ORM overhead. All DB access sits inside `app/db/` and `app/services/retriever.py`, so migrating to SQLAlchemy + PostgreSQL later stays isolated.
- **Hybrid intent parsing (rules first + strict-JSON LLM fallback):** Regex + DB-backed genre vocabulary resolves common queries in <1 ms at zero token cost and makes unit testing deterministic, while an optional strict-JSON LLM fallback handles unanticipated phrasing when rules return `unknown`.
- **Provider abstraction + transient-only retries + template fallback:** `LLMClient` decouples `ChatService` from transport details (`OllamaClient` via `httpx`, `OpenAIClient` via the official SDK). Exponential-backoff retries target only transient errors (timeouts, connection drops, `429`/`5xx`) while failing fast on `401`/missing keys. If the LLM remains unavailable, `ChatService` degrades gracefully to a template answer built from the retrieved SQLite rows (`used_fallback: true`).
- **Title lookup cascade & vote-count guardrails:** `get_movie_by_title` cascades from exact case-insensitive match -> partial `LIKE` (prefix ranked first) -> `difflib.get_close_matches` fuzzy fallback for typos, and `top_rated` enforces `min_vote_count` so 3-vote outliers do not outrank widely reviewed films.

---

## Known Limitations & Future Improvements

### Known Limitations / Incomplete Parts
- **In-memory `session_id` history:** Conversation history (`OrderedDict` LRU of up to 500 sessions / 5 turns) lives inside a single worker process. State is lost on restart and not shared across workers.
- **In-memory cosine scan for embeddings:** `hybrid_search.py` scans stored `movie_embeddings` in NumPy (~7.3 MB for 4,803 rows, <1 ms), which works cleanly at POC scale but would need an ANN index (`sqlite-vec`, `pgvector`, or FAISS) for millions of rows.
- **Synchronous request path:** `sqlite3` and `LLMClient` calls run synchronously in FastAPI's threadpool rather than async I/O.
- **Static dataset:** TMDB 5000 covers movies up to ~2017; newer releases (such as 2020+) are absent unless an updated CSV is ingested.

### Future Improvements
- **ANN vector indexing:** Replace the full NumPy matrix scan with `sqlite-vec` / `pgvector` HNSW indexes for multi-million-row catalogs.
- **Caching:** Cache frequent read-only queries (`/genres`, popular `ParsedQuery` results, or LLM responses) in Redis or an in-memory TTL cache.
- **Pagination & sorting:** Add cursor/offset pagination (`offset`, `total`) on `/movies/search` and configurable sort orders.
- **Authentication & rate limiting:** Add API-key/JWT auth and per-client rate limiting to protect LLM quota.
- **Streaming responses:** Support Server-Sent Events (SSE) on `/chat/stream` so tokens stream to the UI immediately.
- **Persistent sessions & migrations:** Move session state to Redis/Postgres and adopt Alembic for schema evolution.
