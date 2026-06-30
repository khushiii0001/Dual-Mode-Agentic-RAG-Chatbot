from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "orders.db"

SQL_SYSTEM_PROMPT = """You generate safe SQLite SELECT queries for an orders database.

Orders table schema:
orders(order_id TEXT, customer TEXT, product TEXT, amount REAL, status TEXT, order_date TEXT)

Status values: pending, delivered, shipped, processing, returned
order_date format: YYYY-MM-DD
Today's date is 15 June 2026.

Return ONLY a valid SQLite SQL query, nothing else.
Use only the orders table and the listed columns.
If you do not have enough context to answer, say 'I don't have that information.' Do not invent policy text. Do not invent SQL column names.
Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, DETACH, REPLACE, TRUNCATE, or VACUUM statements.
"""


def _extract_sql(candidate: str) -> str:
    cleaned = candidate.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned.rstrip(";").strip()


def _is_safe_select(sql: str) -> bool:
    normalized = re.sub(r"\s+", " ", sql.strip(), flags=re.MULTILINE).lower()
    if not normalized.startswith("select "):
        return False
    forbidden = [
        " insert ",
        " update ",
        " delete ",
        " drop ",
        " alter ",
        " create ",
        " pragma ",
        " attach ",
        " detach ",
        " replace ",
        " truncate ",
        " vacuum ",
    ]
    padded = f" {normalized} "
    return ";" not in normalized and not any(keyword in padded for keyword in forbidden)


def run_sql_query(natural_language_question: str, llm_client: Any) -> dict:
    try:
        response = llm_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            max_tokens=300,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": SQL_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": f"Question: {natural_language_question}",
                }
            ],
        )
        raw_sql = response.choices[0].message.content if response.choices else ""
        sql = _extract_sql(raw_sql)

        if sql == "I don't have that information.":
            return {"sql": "", "results": [], "error": sql}

        if not _is_safe_select(sql):
            return {"sql": sql, "results": [], "error": "Unsafe SQL rejected. Only single SELECT statements are allowed."}

        engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
        with engine.connect() as connection:
            rows = connection.execute(text(sql)).mappings().all()

        return {"sql": sql, "results": [dict(row) for row in rows], "error": None}
    except Exception as exc:
        return {"sql": "", "results": [], "error": str(exc)}
