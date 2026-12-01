
import sqlite3

from config import DB_PATH

DB_NAME = DB_PATH


def connect():
    """Connect to GROOD's SQLite database."""
    return sqlite3.connect(DB_NAME)


def initialize():
    """Create the memory tables if they do not already exist."""
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()


def save_message(role, content):
    """Save a user or assistant message with an explicit timestamp."""
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO messages (role, content, created_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            """,
            (role, content)
        )
        conn.commit()


def get_recent_messages(limit=12):
    """Return the latest messages in chronological order."""
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT role, content
            FROM messages
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        rows = cursor.fetchall()

    return [
        {"role": role, "content": content}
        for role, content in reversed(rows)
    ]


def save_fact(fact):
    """Save a fact, avoiding duplicate entries."""
    fact = fact.strip()

    if not fact:
        return False

    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute(
            "INSERT OR IGNORE INTO facts (fact) VALUES (?)",
            (fact,)
        )

        conn.commit()
        return cursor.rowcount > 0


def get_facts():
    """Return all saved facts."""
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT fact
            FROM facts
            ORDER BY id ASC
        """)

        return [row[0] for row in cursor.fetchall()]


def delete_fact(fact):
    """Delete a saved fact by its exact text."""
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM facts WHERE fact = ?",
            (fact.strip(),)
        )

        conn.commit()
        return cursor.rowcount > 0


# Initialize the database when this module is loaded.
initialize()
