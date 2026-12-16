# Expense Tracker Specification

This document describes what the project does, what it is made of, and how each feature behaves and is implemented. The goal is that a reader could build a functionally equivalent version without reading the source code.

---

## 1. Overview

The user uploads a credit card statement CSV. The system assigns each transaction a spending category (dining, transportation, shopping, …) and then provides:

- A transaction list where categories can be changed by hand. A change can be saved as a rule that applies automatically from then on.
- A spending-by-category chart.
- Question answering (chat) over the spending summary.
- Rule-based flags for unusual transactions.
- Promo-code search for the chains the user visits most, with every deal checked against its source page.
- A command-line evaluation script that measures categorization accuracy on hand-labeled data.

The system has three parts:

```
Streamlit frontend (app.py, :8501)
        │  HTTP (requests)
        ▼
FastAPI backend (main.py, :8000) ──► OpenAI API (gpt-4o-mini)
        │                        └─► Tavily search API (deals only)
        ▼
Database: SQLite (default, local file) or PostgreSQL 16 (Docker)
```

## 2. Tech stack

| Purpose | Choice |
|---|---|
| Language | Python 3.9+ (3.12 in the Docker image) |
| Backend | FastAPI + uvicorn |
| ORM | SQLAlchemy 2.0 |
| Database | SQLite; PostgreSQL 16 with the psycopg 3 driver |
| Data processing | pandas, numpy |
| LLM | OpenAI `gpt-4o-mini` in JSON mode (`response_format={"type": "json_object"}`) |
| Web search | Tavily (`tavily-python`) |
| Frontend | Streamlit |
| Deployment | Dockerfile + Docker Compose |
| Tests | pytest, FastAPI `TestClient` |

Dependencies (`requirements.txt`): `openai fastapi uvicorn python-dotenv pandas tavily-python streamlit sqlalchemy python-multipart psycopg[binary]`. Tests also need `pytest`.

## 3. File layout

```
main.py              FastAPI app: all endpoints, upload, anomaly detection, deal refresh
database.py          DB connection, table definitions, built-in rules, transaction IDs, startup schema upgrade
classifier.py        Categorization pipeline (user rules → built-in rules → LLM), shared by the backend and the eval script
deals.py             Deal search: identify merchants, search, extract, verify
app.py               Streamlit frontend
evaluate.py          Categorization accuracy evaluation script
benchmarks/bench.py  Load test (synthetic data + fake LLM)
tests/               pytest tests (fake LLM, fake search, no network)
Dockerfile, docker-compose.yml
.env                 OPENAI_API_KEY, TAVILY_API_KEY (not in git)
data/                Real statements and labels (not in git)
```

## 4. Configuration

| Environment variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI key | none |
| `TAVILY_API_KEY` | Tavily key, used only by the deals feature | none |
| `DATABASE_URL` | Database URL | `sqlite:///expense_tracker.db` |
| `API_URL` | Backend URL used by the frontend | `http://127.0.0.1:8000` |
| `DEALS_DEBUG_DIR` | If set, each brand's search pages, candidate deals and verdicts are saved as JSON | unset |
| `TEST_DATABASE_URL` | Database for tests; a temporary SQLite file if unset | unset |

URLs starting with `postgres://` or `postgresql://` are rewritten to `postgresql+psycopg://` to use the psycopg 3 driver. The engine uses `pool_pre_ping=True`.

When the backend starts (at module import) it loads `.env`, runs `init_db()`, and creates the OpenAI and Tavily clients.

## 5. Data model

### transactions

| Column | Type | Notes |
|---|---|---|
| `id` | String, primary key | Deterministic hash, see 6.1 |
| `date` | Date | Transaction date |
| `description` | String | Merchant description as it appears on the statement |
| `amount` | Numeric(12,2), read as float in Python | Positive = spending; negative = payment, cashback or refund |
| `category` | String | The bank's own category from the CSV, if any |
| `predicted_category` | String | Category assigned by this system; NULL when not yet categorized |
| `category_source` | String | Where the category came from: `manual` (one transaction fixed by hand), `user_rule`, `rule` (built-in rule), `llm` |
| `created_at` | DateTime | |

Indexes: `date`, `predicted_category`.

### categories

`name` (primary key), `created_at`. When the table is empty these defaults are inserted:

`Food & Dining, Groceries, Transportation, Shopping, Entertainment, Software & Subscriptions, Insurance, Utilities, Healthcare, Travel, Other`

Two reserved categories are not stored in this table. They mark money that isn't spending and are excluded from spending totals:

- `Card Payment`: paying the credit card bill
- `Rewards & Cashback`: cashback and statement credits

Refunds are **not** a reserved category. A refund keeps its merchant's category and nets out against it in totals ($40 purchase + $25 refund = $15 of Shopping).

### merchant_rules

`id` (autoincrement), `pattern` (unique, stored as normalized upper-case text), `category`, `created_at`, `updated_at`. Meaning: any transaction whose merchant name contains `pattern` gets `category`.

### merchant_profiles

Cache of the LLM's identification of each merchant. `merchant` (primary key, normalized merchant name), `brand` (may be NULL), `kind` (type of business, e.g. "gas station"), `is_chain` (boolean), `identified_at`.

### deals

`id`, `brand`, `dedupe_key` (the upper-cased code if there is one, else the normalized description), `code`, `description`, `discount_type` (percent / amount / bogo / free_item / other), `discount_value`, `min_spend`, `expires_on` (Date), `conditions`, `quote` (verbatim text from the page), `source_url`, `source_title`, `found_at`, `last_seen_at`. Unique constraint on `(brand, dedupe_key)`.

### deal_searches

`brand` (primary key, lower-case), `searched_at`. The last time each brand was searched, used for the 24-hour cache.

### Startup schema upgrade `upgrade_schema()`

`create_all` only creates missing tables; it doesn't add columns or change types. An idempotent upgrade function runs on every startup:

1. Add `category_source` to `transactions` if missing.
2. PostgreSQL only: if `amount` isn't `NUMERIC(12,2)`, run `ALTER ... TYPE NUMERIC(12,2) USING round(amount::numeric, 2)`; if `date` isn't `DATE`, convert it.
3. Add `kind` to `merchant_profiles` if missing.
4. Create any missing indexes.

## 6. Features

### 6.1 Upload a statement `POST /upload`

Input: a multipart file (CSV).

Steps:

1. Read the CSV with pandas.
2. **Detect columns.** Send the column names and the first 3 rows to the LLM and ask for JSON:
   `{"description_col", "amount_col", "date_col", "type_col", "category_col"}`; the last two may be null. The date must be the transaction date, not the posting date.
3. Check that the description, amount and date columns actually exist; otherwise return `{"error": ..., "detected_mapping": ...}`.
4. If there is an income/expense type column, keep rows whose type contains `expense / debit / withdrawal / dr` (filter only if at least one row matches).
5. **Normalize.**
   - Date: `pd.to_datetime(errors="coerce")`, keep the date part.
   - Amount: `pd.to_numeric(errors="coerce")`, round to 2 places.
   - Description: strip whitespace.
   - Bank category column, if present.
   - Rows with an invalid date or amount are dropped and counted.
6. **Transaction ID.** The first 16 hex characters of `sha1(f"{date}|{description}|{amount:.2f}|{occurrence}")`. `occurrence` is the index of this row among rows in the same file with the same (date, description, amount), from `groupby(...).cumcount()`. As a result:
   - Uploading the same file again produces identical IDs, so nothing is inserted twice.
   - Two genuine identical purchases on the same day get occurrences 0 and 1 and are kept as two rows.
7. **Write.** Use `INSERT ... ON CONFLICT (id) DO NOTHING RETURNING id`, passing the whole list of records to `session.execute(stmt, records)` so SQLAlchemy batches it into multi-row INSERTs. The number of newly inserted rows is the number of rows `RETURNING` gives back. SQLite and PostgreSQL each use their own dialect's `insert()`.

   Don't first run `SELECT id WHERE id IN (all IDs)` and then insert: PostgreSQL allows at most 65,535 bind parameters per statement, so large files fail.

Returns: `{"rows", "inserted", "duplicates", "skipped_invalid", "columns", "detected_mapping"}`.

### 6.2 Categorize `POST /classify?reclassify=false`

- By default, only transactions with `predicted_category IS NULL` are processed.
- With `reclassify=true`, all transactions are processed again except those with `category_source = 'manual'`.
- With no transactions at all, returns `{"error": "No data uploaded yet"}`.
- Results are written back with one bulk `UPDATE` by primary key (executemany) setting `predicted_category` and `category_source`.
- Returns all transactions (same as `GET /transactions`).

The pipeline is `predict_categories(client, transactions, categories, use_bank_hint=False, user_rules=None)` in `classifier.py`. Each transaction tries, in order:

**① User rules**

- Merchant name normalization `merchant_key(desc)`: `clean_description`, then upper-case and collapse whitespace.
- `clean_description` removes `APPLE PAY ENDING IN xxxx`, digit runs of 10 or more, and `ddd-ddd-dddd` phone numbers.
- Matching: `pattern in merchant_key(desc)`. When several rules match, the one with the **longest pattern** wins.
- Rules pointing at a deleted category are ignored.

**② Built-in rules** (`rule_based_category(desc, amount)`), for negative amounts only:

- Matches `CASH ?BACK|REWARD|REBATE|STATEMENT CREDIT|STMT CRDT` → `Rewards & Cashback`
- Matches `PAYMENT - THANK YOU|AUTO-?PAY|AUTOMATIC PAYMENT|ONLINE PAYMENT|INTERNET PAYMENT|MOBILE PAYMENT|PAYMENT RECEIVED` → `Card Payment`
- A bare `PMT` is deliberately not matched, because refunds can look like `AMAZON MKTPLACE PMTS`.

**③ LLM**

- Remaining transactions are deduplicated by `(clean_description, bank category or None)`, so each merchant is asked about once.
- Batches of 100 merchants (`CLASSIFY_BATCH_SIZE`), up to 4 batches at a time (`ThreadPoolExecutor`, `LLM_CONCURRENCY`).
- Request format: `[{"id": 0, "description": "..."}, ...]`; the expected answer is `{"0": "category", "1": "category"}`. The LLM **answers by id** and never echoes merchant names, so a slightly rewritten name can't fail to match.
- Allowed categories = the user's categories + `Card Payment`. The system prompt says `Card Payment` is only for paying the card bill, and merchant refunds get the merchant's normal category.
- Post-processing:
  - An id with no answer → `Other`, counted in `unanswered`
  - A category not in the allowed list → `Other`
  - A positive amount labeled `Card Payment` → `Other`

Returns: `categories`, `sources`, `by_rule`, `llm_calls`, `llm_merchants`, `unanswered`.

With `use_bank_hint=True`, the bank's category is attached to each item as `bank_category` and the prompt says it is only a hint. This is off in the app (evaluation showed it lowers accuracy, see section 7).

### 6.3 Viewing and fixing categories

**`GET /transactions`**: all transactions, ordered by date then ID. Only the needed columns are queried, without loading ORM objects. Each item: `id, date (ISO), description, amount (float), category, predicted_category, category_source`.

**`POST /transactions/{id}/category?category=&apply_to_merchant=true&pattern=`**

- `category` must be an existing category or a reserved one.
- `apply_to_merchant=false`: change only this transaction and set `category_source='manual'`.
- `apply_to_merchant=true` (default):
  1. `pattern` defaults to this transaction's full normalized merchant name. The user can shorten it (e.g. `LYFT`). It is upper-cased and whitespace is collapsed.
  2. `pattern` must be contained in this transaction's merchant name, otherwise an error is returned.
  3. If a rule with the same `pattern` exists, its category is updated; otherwise a rule is created.
  4. If this transaction was `manual`, that mark is cleared so it follows the rule.
  5. All user rules are re-applied to every non-`manual` transaction (`apply_user_rules`); transactions whose category changes become `user_rule`.
- Returns `{"success", "updated", "rule"}`.

**`GET /rules`**: rules ordered by pattern.

**`DELETE /rules/{id}`**: deletes the rule, then clears the category of transactions labeled by a user rule whose merchant name contains the deleted pattern. The remaining rules are then re-applied, so a broader rule takes over where one matches. Transactions still without a category go to the built-in rules and the LLM on the next `/classify`. Returns `{"cleared", "reassigned_by_other_rules"}`.

**Category management:**

- `GET /categories`
- `POST /categories/add?name=`: rejects reserved names and existing names
- `DELETE /categories/delete?name=`

### 6.4 Chat `POST /chat?question=`

1. SQL sums amounts grouped by `COALESCE(predicted_category, 'Uncategorized')`, excluding the two reserved categories (refunds stay in and net out).
2. The `{category: total}` summary goes to the LLM as the system message ("You are a financial advisor..."), with the user's question as the user message.
3. Returns `{"answer": ...}`.

### 6.5 Unusual transactions `POST /fraud`

Three rules are computed over all transactions; a transaction is flagged if any matches, with the reasons attached:

1. **Same-day duplicates**: more than 2 charges at the same merchant on the same day. Uses `groupby([date, description]).transform("size")`.
2. **Unusual amount**: more than 3× the merchant's average amount and more than $50. Uses `groupby(description).transform("mean")`.
3. **High frequency**: more than 5 charges at the same merchant within `[date - 7 days, date]` (same day included). For each merchant, sort the dates and use `np.searchsorted` to find the left and right edges of the window; the difference is the count.

Overall O(n log n). Don't scan the whole table for every transaction; that is O(n²).

Returns: `{"total_transactions", "flagged_count", "flagged_transactions": [{"date", "merchant", "amount", "flagged": true, "reasons": [...]}]}`.

### 6.6 Deals `POST /deals/refresh?limit=5&force=false`, `GET /deals`

Constants:

- Only the last 90 days are considered.
- At most 50 merchants are considered.
- Searches are cached for 24 hours.
- Up to 4 brands are searched at a time.

**Step 1: pick merchants (by number of visits, not by spend)**

- The window ends at the latest purchase in the data (not today) and covers the 90 days before it; only positive amounts count.
- Excluded categories: `Software & Subscriptions, Utilities, Insurance, Rent, Healthcare`, and the two reserved categories. Uncategorized transactions are kept.
- Counts are merged by `merchant_key`, sorted descending, top 50 kept.

**Step 2: identify merchants** (`identify_merchants`)

- Merchants not yet in the database are identified in one batched LLM call. Old records that are chains but have no `kind` are identified again.
- Input `[{"id", "merchant"}]`; output `{"id": {"brand", "kind", "chain"}}`.
  - Example: `MCDONALD'S F1234 SEATTLE WA` → McDonald's, fast food restaurant, chain=true.
  - A single local shop → chain=false.
- An empty brand means not a chain. Results are stored in `merchant_profiles`.

**Step 3: merge by brand**

- Visits to several stores of one brand are added together.
- Brand names are compared case-insensitively (the LLM may write "IKEA" one time and "Ikea" the next).
- The top `limit` brands by visits are kept.
- Brands searched in the last 24 hours (per `deal_searches`) are skipped unless `force=true`.

**Step 4: for each brand, search → extract → verify** (`find_deals_for_brand`)

Search, `search_pages`: Tavily query `"{brand} {kind} promo code coupon"` with these parameters:

- `country="united states"` (only boosts US results; doesn't guarantee US-only)
- `exclude_domains=["tavily.com"]`
- `max_results=5`
- `time_range="month"`
- `include_raw_content="text"`

Only results with page text and a URL are kept: `{url, title, text}`.

Extract, `extract_deals`: each page's title and first 8000 characters of text are numbered and sent to the LLM. The prompt requires:

- Only deals that clearly belong to this brand and are usable in the US. Ignore other businesses with the same name or abbreviation, and deals in other countries or currencies.
- Skip discounts on one specific product; keep store-wide, category-wide, membership and first-order deals.
- Never guess or complete a code.
- Each deal returns: `page, code, description, discount_type, discount_value, min_spend, expires_on, conditions, quote`.
- `quote` must be a sentence copied verbatim from the page that states the deal.

It returns `{"deals": [...]}`.

Verify, `verify_deal`: rules only, no LLM. Text is first normalized:

- NFKC
- curly quotes → straight quotes
- all dash variants → `-`
- non-breaking spaces → normal spaces
- lower-case
- collapsed whitespace

Checks run in order. The first failing check rejects the deal and records the reason:

| Check | Rejection reason |
|---|---|
| Not a dict | malformed |
| `page` isn't a valid index | unknown page |
| No description | no description |
| Quote shorter than 15 characters, or not in the page text after normalization | quote not in page |
| Code is a placeholder such as `NONE, N/A, NULL, AUTOMATIC` | treated as no code; continue |
| Code shorter than 3 characters, or not on the page as a whole token (no letter or digit directly before or after) | code not in page |
| Code not in the quote as a whole token | code not in quote |
| Brand name (letters and digits only) not in "title + URL + quote" | brand not on page |
| Quote contains `£ € ¥ ₹` or GBP/EUR/CAD/AUD/INR/NZD | non-US deal |
| Page has more foreign currency symbols than `$` | non-US page |
| No code, no discount value, and type isn't free_item / bogo | no concrete discount |
| Discount value not in the quote (percent: `20%` or `20 percent`; amount: `$20`, `$20.00`, `20¢`, `20 cents`) | discount not in quote |
| Minimum spend not in the quote as an amount | min spend not in quote |
| Expiry date before today (an unparseable date counts as no expiry) | expired |

A deal that passes is converted to database fields. `dedupe_key` = the upper-cased code, or the normalized description when there is no code. Within a brand, only the first deal per key is kept.

The function returns `{"deals", "pages", "candidates", "rejected": {reason: count}}`. With `DEALS_DEBUG_DIR` set, the pages, candidates and verdicts are written to `{brand}.json`. Changed verification rules can then be replayed on the same pages without searching again.

**Step 5: save**

- Insert or update deals by (brand, case-insensitive; dedupe_key), setting `last_seen_at` to this run's time.
- Old deals for the brand that weren't found again are deleted (a new search replaces all of a brand's deals).
- Update `deal_searches`.
- An error for one brand is recorded only in that brand's report and doesn't affect the others.

`/deals/refresh` returns `{"brands": [{"brand", "visits", "status": "searched"|"cached"|"error", "pages", "candidates", "kept", "rejected", "error"}]}`.

`GET /deals` returns unexpired deals grouped by brand; within a brand, deals with a code come first, then by `last_seen_at` descending.

### 6.7 Frontend (Streamlit, 5 pages selected in the sidebar)

1. **Upload & Classify**: upload a CSV; shows "Read N transactions: X new, Y already stored, Z skipped" and the detected column mapping. "Classify with AI" then shows a bar chart by category (reserved categories excluded, refunds netted, only categories with a positive net shown) and the transaction table.
2. **Transactions**:
   - The transaction table with a "labeled by" column (you / your rule / built-in rule / AI), and a checkbox to show only `Other`.
   - Fix-a-category section:
     1. Pick a transaction. The option value is the transaction ID; the label shows date, description, amount and current category.
     2. Pick the new category.
     3. Check "remember this for the merchant" (on by default) and optionally enter a shorter pattern.
     4. Save.
3. **Deals**:
   - Inputs: how many brands to search (1–10) and whether to force a new search; then "Find deals".
   - For each brand: visit count, deals kept, candidates, pages, and rejection counts by reason.
   - Below, deals grouped by brand: description, code, minimum spend, conditions, expiry, the quote, and a source link.
   - `$` in text must be escaped as `\$`, otherwise Streamlit renders the text between two `$` signs as a LaTeX formula.
4. **Chat**: chat interface with history in `st.session_state`; each question calls `/chat`.
5. **Settings**: category list (deletable), merchant rule list (deletable), add a category.

## 7. Evaluation script `evaluate.py`

```
python evaluate.py LABELS.csv [--out FILE] [--default-categories] [--bank-hint]
                              [--simulate-corrections [--split-date YYYY-MM-DD]]
```

**Input CSV**

- Required columns: `description, amount, true_category`
- Optional columns:
  - `date`
  - `bank_category`
  - `label_source`: `bank` if the label was mapped from the bank's category, `manual` if it was fixed by hand

**Process**

1. Exit with a message if the labels use a category the classifier can't choose.
2. Call the same `predict_categories` as the backend.

**Output**

- Overall accuracy, then accuracy for the rules portion, the LLM portion, the LLM per unique merchant, and per `label_source` group
- Count, precision and recall per category
- Mistakes, aggregated by (merchant, true category, predicted category)
- `--out`: save per-transaction predictions
- `--bank-hint`: turn on the bank-category hint, for the comparison experiment

`--simulate-corrections` simulates a user fixing mistakes:

1. Split at the median date (or `--split-date`).
2. Each wrong transaction in the first half produces a rule: full normalized merchant name → true category.
3. Apply those rules to the second half's predictions, compare accuracy before and after, and report how many correct predictions the rules made wrong.

User rules have the highest priority, so overriding the LLM results directly is equivalent to re-running the pipeline, and no extra LLM calls are needed.

The author's labeled data is one year of Discover transactions (318 rows) and is not in the repository.

## 8. Load test `benchmarks/bench.py`

- Generates synthetic statements: about 40% chain names with a store number and city, the rest randomly combined local shop names, plus card payment and cashback rows.
- Runs the FastAPI app in-process against `DATABASE_URL` (the database is wiped first).
- The LLM is fake: each call sleeps `scale × (0.5 + 0.11 × merchants in the batch)` seconds to mimic real API latency, at no cost.
- Times upload, classification and `/fraud`.

```
python benchmarks/bench.py --rows 100000 --merchants 2000 --fraud-max-rows 100000
```

## 9. Tests

- `tests/conftest.py`:
  - Sets environment variables before the app is imported: a temporary SQLite file or `TEST_DATABASE_URL`, and fake API keys.
  - `FakeLLM` replaces `client.chat.completions.create`. It recognizes the request type from the message content (column detection, categorization, merchant identification, deal extraction) and returns results each test can configure.
  - Like the real API, `FakeLLM` requires the word "json" in the messages of JSON-mode requests.
  - `FakeTavily` returns preset pages by brand prefix and records the call parameters.
- Coverage:
  - Built-in rules; refunds are not treated as card payments
  - Transaction ID determinism and same-day duplicates
  - Pipeline order and deduplication
  - Handling of invalid LLM answers
  - Upload dedupe, including uploads spanning many insert batches
  - What `/chat` totals include
  - Correction rules: longest match, automatic use on future uploads, manual fixes surviving reclassification, fallback after deleting a rule
  - Adding missing columns to an old database
  - Every deal verification rule (cases taken from errors seen in real runs)
  - Deal refresh ranking, caching, forced search, hiding expired deals, one brand failing, brand spelling changes
  - Vectorized anomaly detection producing the same output as the old per-row implementation
  - The evaluation script
- 51 tests in total, run on both SQLite and PostgreSQL.

## 10. Running it

Docker (PostgreSQL + backend + frontend, ports bound to 127.0.0.1 only):

```
docker compose up --build
# Frontend http://localhost:8501, API docs http://localhost:8000/docs
```

- `db`: `postgres:16-alpine`, user/password `expense/expense`, database `expense_tracker`, with a healthcheck.
- `api`: reads `.env`, starts after `db` is healthy.
- `ui`: same image, command changed to run streamlit, `API_URL=http://api:8000`.
- The Dockerfile is based on `python:3.12-slim` and copies only `*.py`. `.dockerignore` excludes `.env` and `data/`.

Without Docker (SQLite):

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
streamlit run app.py
```

## 11. Implementation conventions

- Endpoints are plain `def`, not `async def`: the database driver, OpenAI client and pandas they call are all blocking. FastAPI runs plain `def` endpoints in a thread pool, so they don't block the event loop.
- OpenAI JSON mode requires the word "json" somewhere in the messages; otherwise the API returns 400.
- SQLite NUMERIC columns can return whole amounts as int, so amounts are converted to float before being returned.

## 12. Known limitations

- Giving the LLM the bank's category as a hint lowers accuracy; how to use the bank's category is still unsolved.
- Evaluated on data from only one bank (Discover).
- Deal verification only shows that the page says it, not that the code still works. It can't tell regional restrictions (e.g. one state only) or whether a source is trustworthy, and the stricter the rules, the more real deals are missed.
- Uploads read the whole CSV into memory; `GET /transactions` isn't paginated.
