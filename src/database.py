
import os
from pathlib import Path
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_connection():
    """Create a PostgreSQL database connection."""

    return psycopg.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        row_factory=dict_row,
    )


def initialize_database():
    """Create the conversation history table and index."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id UUID NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_conversation_history_conversation_id
                ON conversation_history (conversation_id, created_at);
            """)


def save_conversation(
    conversation_id: UUID,
    question: str,
    answer: str,
    sources: list[str],
):
    """Save one question-and-answer exchange."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversation_history
                    (conversation_id, question, answer, sources)
                VALUES (%s, %s, %s, %s);
                """,
                (conversation_id, question, answer, psycopg.types.json.Jsonb(sources)),
            )


def get_conversation_history(conversation_id: UUID):
    """Retrieve all exchanges for one conversation."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    conversation_id,
                    question,
                    answer,
                    sources,
                    created_at
                FROM conversation_history
                WHERE conversation_id = %s
                ORDER BY created_at ASC, id ASC;
                """,
                (conversation_id,),
            )

            return cur.fetchall()
