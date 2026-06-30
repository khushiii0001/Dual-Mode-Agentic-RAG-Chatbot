from __future__ import annotations

from pathlib import Path
from typing import Iterable

import chromadb
import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
DB_PATH = BASE_DIR / "orders.db"
COLLECTION_NAME = "emb_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
ORDER_COLUMNS = ["order_id", "customer", "product", "amount", "status", "order_date"]
model = SentenceTransformer(EMBEDDING_MODEL)


def get_chroma_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_text(text_value: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> Iterable[str]:
    clean_text = " ".join(text_value.split())
    if not clean_text:
        return

    start = 0
    while start < len(clean_text):
        end = min(start + chunk_size, len(clean_text))
        yield clean_text[start:end]
        if end == len(clean_text):
            break
        start = max(end - overlap, start + 1)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return model.encode(texts).tolist()


def ingest_pdfs() -> int:
    collection = get_chroma_collection()
    existing_count = collection.count()
    if existing_count > 0:
        print(f"Chroma collection already has {existing_count} documents. Skipping PDF ingestion.")
        return existing_count

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR}. Chroma collection remains empty.")
        return 0

    print(f"Found {len(pdf_files)} PDF files. Starting ingestion.")
    texts: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for pdf_file in pdf_files:
        print(f"Reading {pdf_file.name}")
        reader = PdfReader(str(pdf_file))
        for page_index, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for local_chunk_index, chunk in enumerate(chunk_text(page_text), start=1):
                chunk_id = f"{pdf_file.stem}-p{page_index}-c{local_chunk_index}"
                texts.append(chunk)
                metadatas.append(
                    {
                        "source": pdf_file.name,
                        "page": page_index,
                        "chunk_id": chunk_id,
                    }
                )
                ids.append(chunk_id)

    if not texts:
        print("PDF files contained no extractable text. Chroma collection remains empty.")
        return 0

    batch_size = 64
    for batch_start in range(0, len(texts), batch_size):
        batch_end = batch_start + batch_size
        batch_texts = texts[batch_start:batch_end]
        embeddings = embed_texts(batch_texts)
        collection.add(
            ids=ids[batch_start:batch_end],
            documents=batch_texts,
            embeddings=embeddings,
            metadatas=metadatas[batch_start:batch_end],
        )
        print(f"Indexed {min(batch_end, len(texts))}/{len(texts)} chunks.")

    total_count = collection.count()
    print(f"PDF ingestion complete. Chroma collection now has {total_count} chunks.")
    return total_count


def load_orders_csv() -> int:
    csv_path = DATA_DIR / "orders.csv"
    engine = create_engine(f"sqlite:///{DB_PATH}", future=True)

    if not csv_path.exists():
        print(f"orders.csv not found at {csv_path}. Creating empty orders table.")
        empty_orders = pd.DataFrame(columns=ORDER_COLUMNS)
        empty_orders.to_sql("orders", engine, if_exists="replace", index=False)
        return 0

    orders = pd.read_csv(csv_path, dtype={"order_id": str, "customer": str, "product": str, "status": str, "order_date": str})
    missing_columns = [column for column in ORDER_COLUMNS if column not in orders.columns]
    if missing_columns:
        raise ValueError(f"orders.csv is missing required columns: {', '.join(missing_columns)}")

    orders = orders[ORDER_COLUMNS].copy()
    orders["amount"] = pd.to_numeric(orders["amount"], errors="coerce").fillna(0.0)
    orders.to_sql("orders", engine, if_exists="replace", index=False)

    with engine.connect() as connection:
        count = connection.execute(text("SELECT COUNT(*) FROM orders")).scalar_one()

    print(f"Loaded {count} orders into {DB_PATH}.")
    return int(count)


def ensure_ingested() -> dict[str, int]:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    collection = get_chroma_collection()
    docs_count = collection.count()
    if docs_count == 0:
        docs_count = ingest_pdfs()
    else:
        print(f"Chroma collection has {docs_count} chunks. Startup PDF ingestion not needed.")

    orders_count = 0
    if not DB_PATH.exists():
        orders_count = load_orders_csv()
    else:
        engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
        try:
            with engine.connect() as connection:
                orders_count = int(connection.execute(text("SELECT COUNT(*) FROM orders")).scalar_one())
            print(f"SQLite database already has {orders_count} orders.")
        except Exception:
            print("Existing orders.db is unreadable or missing the orders table. Reloading from CSV.")
            orders_count = load_orders_csv()

    return {"docs_indexed": int(docs_count), "orders_count": int(orders_count)}


if __name__ == "__main__":
    ensure_ingested()
