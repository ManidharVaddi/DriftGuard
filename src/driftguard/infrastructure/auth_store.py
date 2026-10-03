"""Authentication store using SQLite for allowed users."""

import sqlite3
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class AuthStore:
    """Manages allowed users in a local SQLite database."""

    def __init__(self, db_path: str = "data/auth/users.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.ensure_demo_users()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn


    def _init_db(self) -> None:
        """Create the allowed_users table if it does not exist."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS allowed_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    name TEXT,
                    role TEXT DEFAULT 'junior',
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()
        logger.info("Auth database initialized at %s", self.db_path)

    def add_user(self, email: str, name: str = "", role: str = "junior") -> bool:
        """Add a new allowed user. Returns True if added successfully."""
        email = email.strip().lower()
        if not email or "@" not in email:
            return False

        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO allowed_users (email, name, role, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (email, name.strip(), role, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
            logger.info("Added allowed user: %s", email)
            return True
        except sqlite3.IntegrityError:
            logger.warning("User already exists: %s", email)
            return False
        
    def ensure_demo_users(self) -> None:
        """Create demo login users if they do not already exist."""
        demo_users = [
            {"email": "demo@driftguard.local", "name": "Demo User", "role": "head"},
            {"email": "junior@driftguard.local", "name": "Junior Demo", "role": "junior"},
        ]
        for user in demo_users:
            if not self.is_allowed(user["email"]):
                self.add_user(
                    email=user["email"],
                    name=user["name"],
                    role=user["role"],
                )

    def is_allowed(self, email: str) -> bool:
        """Check if an email is allowed to log in."""
        email = email.strip().lower()
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM allowed_users WHERE email = ?", (email,)
            ).fetchone()
        return row is not None

    def get_user(self, email: str) -> Optional[dict]:
        """Return user details if exists."""
        email = email.strip().lower()
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT email, name, role, created_at FROM allowed_users WHERE email = ?",
                (email,),
            ).fetchone()
        if row:
            return dict(row)
        return None

    def list_users(self) -> List[dict]:
        """Return all allowed users."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT email, name, role, created_at FROM allowed_users ORDER BY created_at"
            ).fetchall()
        return [dict(row) for row in rows]

    def remove_user(self, email: str) -> bool:
        """Remove a user by email."""
        email = email.strip().lower()
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM allowed_users WHERE email = ?", (email,)
            )
            conn.commit()
            return cursor.rowcount > 0