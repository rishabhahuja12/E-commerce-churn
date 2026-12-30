#!/usr/bin/env python
"""Safe PostgreSQL seed loader for the cleaned Excel source."""
from pathlib import Path
import os
import pandas as pd
import psycopg2
from psycopg2.extras import execute_batch
from dotenv import load_dotenv
from src.pipeline.data_quality import TRANSACTION_COLUMNS, validate_transactions, _parse_dates

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_STATEMENT_TIMEOUT_MS = 15000


def _read_config_value(key: str) -> str | None:
    """Read secret/config from env vars first, then Streamlit secrets if available."""
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st
        if key in st.secrets:
            secret_val = st.secrets[key]
            return str(secret_val) if secret_val else None
    except Exception:
        pass
    return None


def get_db_connection(
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_SECONDS,
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
):
    """Open a PostgreSQL connection with explicit connect and statement timeouts."""
    options = f"-c statement_timeout={int(statement_timeout_ms)}"
    url = _read_config_value("DATABASE_URL")
    if url:
        return psycopg2.connect(url, connect_timeout=int(connect_timeout), options=options)
    required = ["DB_NAME", "DB_USER", "DB_PASSWORD"]
    missing = [key for key in required if not _read_config_value(key)]
    if missing:
        raise RuntimeError("Missing database configuration: " + ", ".join(missing))
    return psycopg2.connect(
        host=_read_config_value("DB_HOST") or "localhost",
        port=_read_config_value("DB_PORT") or "5432",
        dbname=_read_config_value("DB_NAME"),
        user=_read_config_value("DB_USER"),
        password=_read_config_value("DB_PASSWORD"),
        connect_timeout=int(connect_timeout),
        options=options,
    )

def seed_database(customers_path=None, cleaned_tx_path=None):
    customers_path = Path(customers_path or ROOT / "data" / "raw_customers.csv")
    cleaned_tx_path = Path(cleaned_tx_path or ROOT / "data" / "cleaned_transactions.xlsx")
    if not customers_path.exists() or not cleaned_tx_path.exists():
        raise FileNotFoundError("Seed requires raw_customers.csv and cleaned_transactions.xlsx")
    customers = pd.read_csv(customers_path)
    transactions = pd.read_excel(cleaned_tx_path, sheet_name=0)
    required_customers = {"customer_id", "name", "email", "signup_date", "country"}
    if not required_customers.issubset(customers.columns):
        raise ValueError("Customer file is missing required columns")
    missing = set(TRANSACTION_COLUMNS) - set(transactions.columns)
    if missing:
        raise ValueError("Transaction file is missing: " + ", ".join(sorted(missing)))
    transactions["transaction_date"] = _parse_dates(transactions["transaction_date"])
    transactions["category"] = transactions["category"].fillna("Uncategorized")
    errors = validate_transactions(transactions, customers["customer_id"])
    if errors:
        raise ValueError("Transaction validation failed: " + "; ".join(errors))
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE raw_transactions, customers CASCADE")
            execute_batch(cur, """INSERT INTO customers(customer_id,name,email,signup_date,country)
                                  VALUES (%s,%s,%s,%s,%s)""",
                          customers[["customer_id","name","email","signup_date","country"]].itertuples(index=False, name=None))
            execute_batch(cur, """INSERT INTO raw_transactions(transaction_id,customer_id,transaction_date,
                         order_amount,item_count,category) VALUES (%s,%s,%s,%s,%s,%s)""",
                          transactions[TRANSACTION_COLUMNS].itertuples(index=False, name=None))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return {"customers": len(customers), "transactions": len(transactions)}

if __name__ == "__main__":
    print(seed_database())

