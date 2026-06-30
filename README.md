# EMB Global Dual-Mode Agentic RAG Chatbot

Production-grade Dockerised chatbot that routes questions between unstructured document RAG and structured SQLite analytics, then streams Groq-hosted Llama answers into a clean Next.js chat UI.

## Architecture

```text
User Question
     ↓
 Router Agent (Groq Llama 3.3 70B)
     ↓
 ┌───────────────────────┐
 │  RAG Tool   SQL Tool  │
 │  (ChromaDB) (SQLite)  │
 └───────────────────────┘
     ↓
 Answer Generation (Groq Llama 3.3 70B, streaming)
     ↓
 Next.js Chat UI
```

The backend is FastAPI on Python 3.11. It exposes a streaming `/chat` endpoint using Server-Sent Events and a `/health` endpoint that reports live indexed document and order counts. The frontend is Next.js 14 with the App Router and Tailwind CSS.

## Model & Embedding Choices + Reasoning

- Groq `llama-3.3-70b-versatile`: free hosted Llama 3.3 70B inference with strong instruction-following and fast routing + generation.
- ChromaDB default embeddings: local ONNX-based embeddings with a small built-in model, chosen to avoid PyTorch and keep memory use low for free-tier hosting.
- ChromaDB: zero-infra local vector store, persisted, perfect for this scale.
- SQLite: zero-infra structured store; `orders.csv` loads directly with no database server.

## How Routing Works

The backend uses a two-step agent flow:

1. A Groq-hosted Llama classifier receives the user question and returns only JSON choosing `rag_search`, `sql_query`, `both`, or `none`.
2. The selected tools execute:
   - `rag_search` passes the query text to ChromaDB, retrieves top chunks, and returns citation metadata.
   - `sql_query` asks Groq-hosted Llama for a SQLite query against the fixed `orders` schema, validates that it is a single `SELECT`, and executes it.
   - `both` runs retrieval and SQL, then combines the contexts.
3. Groq-hosted Llama receives the tool context and chat history, then streams the final response token by token.

All LLM prompts include this guard: if there is not enough context, say `I don't have that information.` The SQL tool also instructs the model not to invent SQL column names, and the backend rejects non-SELECT statements before execution.

## Repository Structure

```text
emb-rag-chatbot/
├── backend/
│   ├── main.py
│   ├── agent.py
│   ├── rag.py
│   ├── sql_tool.py
│   ├── ingest.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app/
│   │   ├── page.tsx
│   │   ├── layout.tsx
│   │   └── globals.css
│   ├── components/
│   │   └── ChatWindow.tsx
│   ├── package.json
│   ├── package-lock.json
│   ├── tailwind.config.ts
│   ├── postcss.config.js
│   └── Dockerfile
├── data/
│   ├── orders.csv
│   ├── warranty_policy.pdf
│   ├── returns_policy.pdf
│   ├── product_faq.pdf
│   ├── pricing_discounts_policy.pdf
│   └── hr_leave_policy.pdf
├── docker-compose.yml
├── .env.example
└── README.md
```

`package-lock.json` and `postcss.config.js` are included so the Docker build is reproducible and Tailwind CSS compiles correctly.

## Setup & Run

```bash
git clone <repo>
cd emb-rag-chatbot
cp .env.example .env
# Add your Groq API key to .env
# Replace or add PDF files and orders.csv in the /data folder
docker-compose up --build
# Open http://localhost:3000
```

The backend runs startup ingestion automatically when `chroma_db` is empty or missing. It also creates or refreshes `orders.db` from `data/orders.csv` when needed.

## API

### `POST /chat`

Request:

```json
{
  "question": "How many orders are pending?",
  "history": [
    { "role": "user", "content": "Previous question" },
    { "role": "assistant", "content": "Previous answer" }
  ]
}
```

Response stream:

```text
data: {"type": "meta", "tool": "sql_query", "sql": "SELECT COUNT(*) AS pending_orders FROM orders WHERE status = 'pending'", "citations": []}
data: {"type": "token", "text": "There"}
data: {"type": "token", "text": " are..."}
data: {"type": "done"}
```

### `GET /health`

Returns:

```json
{
  "status": "ok",
  "docs_indexed": 42,
  "orders_count": 8
}
```

## Example Questions to Test

- "What is the refund window?" → RAG
- "How many orders are pending?" → SQL
- "What was total revenue last month?" → SQL
- "Does our returns policy cover order ORD-1207?" → Both
- "What is the weather today?" → Out of scope fallback

## Data Requirements

`orders.csv` must contain exactly these columns:

```text
order_id, customer, product, amount, status, order_date
```

Column types:

- `order_id`: TEXT
- `customer`: TEXT
- `product`: TEXT
- `amount`: REAL
- `status`: TEXT, one of `pending`, `delivered`, `shipped`, `processing`, `returned`
- `order_date`: TEXT formatted as `YYYY-MM-DD`

PDF chunks are stored in ChromaDB with `source`, `page`, and `chunk_id` metadata. RAG answers cite sources in the format `[Source: filename.pdf, Page 2]`.

## Known Limitations

- ChromaDB is local; it will not scale to millions of documents without moving to Pinecone, pgvector, or another production vector store.
- SQL generation may fail on very ambiguous questions; the safe fallback returns an error instead of executing unsafe SQL.
- No auth is configured on API endpoints.
- The app is single-node and not horizontally scalable as-is.
- ChromaDB downloads its default ONNX embedding model on first use; this keeps the RAG path much lighter than PyTorch-based sentence transformers.

## Operational Notes

- Current date context is fixed to `15 June 2026` for all SQL generation prompts.
- SQL safety is enforced in code; only single `SELECT` statements execute.
- CORS allows all origins for local frontend development.
- Gzip compression is enabled in FastAPI.
- ChromaDB persists in Docker volume `chroma_data`; delete that volume to force full re-ingestion.
