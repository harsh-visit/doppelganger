import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote
from uuid import UUID

from app.instrumentation import (
    AttemptOutcome,
    ChatRequestEvent,
    ProviderAttemptEvent,
    RequestOutcome,
)
from app.schemas import ConversationResponse, MessageResponse

_SCHEMA_VERSION = 7
_REQUEST_OUTCOMES = tuple(outcome.value for outcome in RequestOutcome)
_ATTEMPT_OUTCOMES = (
    AttemptOutcome.SUCCEEDED.value,
    AttemptOutcome.PROVIDER_FAILED.value,
    AttemptOutcome.DEADLINE_EXCEEDED.value,
    AttemptOutcome.CANCELLED.value,
)
_LATE_ATTEMPT_OUTCOMES = (
    AttemptOutcome.LATE_COMPLETED.value,
    AttemptOutcome.LATE_FAILED.value,
)
_ERROR_CATEGORIES = (
    "authentication",
    "capacity",
    "configuration",
    "deadline_exceeded",
    "internal_error",
    "invalid_request",
    "model_not_found",
    "network",
    "no_eligible_model",
    "not_found",
    "persistence_error",
    "provider_error",
    "rate_limited",
    "router_shutdown",
    "timeout",
    "transient_server",
)
_USAGE_SOURCES = ("upstream_reported", "gateway_reported", "unknown")


class Database:
    def __init__(self, database_url: str) -> None:
        prefix = "sqlite:///"
        if not database_url.startswith(prefix):
            raise ValueError("Only SQLite database URLs are supported in Phase 1.")
        raw_path = unquote(database_url[len(prefix) :])
        self.path = Path(raw_path)
        if not self.path.is_absolute():
            self.path = Path.cwd() / self.path
        if raw_path != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    model_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported "
                    f"version {_SCHEMA_VERSION}."
                )
            if version < 1:
                self._migrate_to_version_one(connection)
                version = 1
            if version < 2:
                self._migrate_to_version_two(connection)
                version = 2
            if version < 3:
                self._migrate_to_version_three(connection)
                version = 3
            if version < 4:
                self._migrate_to_version_four(connection)
                version = 4
            if version < 5:
                self._migrate_to_version_five(connection)
                version = 5
            if version < 6:
                self._migrate_to_version_six(connection)
                version = 6
            if version < 7:
                self._migrate_to_version_seven(connection)
            connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _migrate_to_version_one(connection: sqlite3.Connection) -> None:
        connection.execute(
            f"""
            CREATE TABLE chat_requests (
                request_id TEXT PRIMARY KEY,
                worker_instance_id TEXT NOT NULL,
                requested_model_id TEXT,
                requested_provider_id TEXT,
                final_model_id TEXT,
                final_provider_id TEXT,
                outcome TEXT CHECK (
                    outcome IS NULL OR outcome IN ({_sql_values(_REQUEST_OUTCOMES)})
                ),
                status_code INTEGER CHECK (
                    status_code IS NULL OR status_code BETWEEN 100 AND 599
                ),
                fallback_used INTEGER CHECK (
                    fallback_used IS NULL OR fallback_used IN (0, 1)
                ),
                started_at TEXT,
                ended_at TEXT,
                duration_ms REAL CHECK (duration_ms IS NULL OR duration_ms >= 0),
                error_category TEXT CHECK (
                    error_category IS NULL
                    OR error_category IN ({_sql_values(_ERROR_CATEGORIES)})
                ),
                CHECK (
                    outcome IS NULL
                    OR (
                        started_at IS NOT NULL
                        AND ended_at IS NOT NULL
                        AND duration_ms IS NOT NULL
                        AND fallback_used IS NOT NULL
                    )
                )
            )
            """
        )
        connection.execute(
            f"""
            CREATE TABLE provider_attempts (
                attempt_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL
                    REFERENCES chat_requests(request_id) ON DELETE CASCADE,
                worker_instance_id TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                candidate_ordinal INTEGER NOT NULL CHECK (candidate_ordinal >= 1),
                candidate_type TEXT NOT NULL CHECK (
                    candidate_type IN ('primary', 'fallback')
                ),
                attempt_ordinal INTEGER NOT NULL CHECK (attempt_ordinal >= 1),
                retry_ordinal INTEGER NOT NULL CHECK (retry_ordinal >= 0),
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                duration_ms REAL NOT NULL CHECK (duration_ms >= 0),
                outcome TEXT NOT NULL CHECK (
                    outcome IN ({_sql_values(_ATTEMPT_OUTCOMES)})
                ),
                error_category TEXT CHECK (
                    error_category IS NULL
                    OR error_category IN ({_sql_values(_ERROR_CATEGORIES)})
                ),
                status_code INTEGER CHECK (
                    status_code IS NULL OR status_code BETWEEN 100 AND 599
                ),
                prompt_tokens INTEGER CHECK (
                    prompt_tokens IS NULL OR prompt_tokens >= 0
                ),
                completion_tokens INTEGER CHECK (
                    completion_tokens IS NULL OR completion_tokens >= 0
                ),
                total_tokens INTEGER CHECK (
                    total_tokens IS NULL OR total_tokens >= 0
                ),
                usage_source TEXT CHECK (
                    usage_source IS NULL OR usage_source IN ({_sql_values(_USAGE_SOURCES)})
                ),
                late_outcome TEXT CHECK (
                    late_outcome IS NULL
                    OR late_outcome IN ({_sql_values(_LATE_ATTEMPT_OUTCOMES)})
                ),
                late_ended_at TEXT,
                late_duration_ms REAL CHECK (
                    late_duration_ms IS NULL OR late_duration_ms >= 0
                ),
                late_error_category TEXT CHECK (
                    late_error_category IS NULL
                    OR late_error_category IN ({_sql_values(_ERROR_CATEGORIES)})
                ),
                late_status_code INTEGER CHECK (
                    late_status_code IS NULL OR late_status_code BETWEEN 100 AND 599
                ),
                late_prompt_tokens INTEGER CHECK (
                    late_prompt_tokens IS NULL OR late_prompt_tokens >= 0
                ),
                late_completion_tokens INTEGER CHECK (
                    late_completion_tokens IS NULL OR late_completion_tokens >= 0
                ),
                late_total_tokens INTEGER CHECK (
                    late_total_tokens IS NULL OR late_total_tokens >= 0
                ),
                late_usage_source TEXT CHECK (
                    late_usage_source IS NULL
                    OR late_usage_source IN ({_sql_values(_USAGE_SOURCES)})
                ),
                CHECK (
                    (late_outcome IS NULL AND late_ended_at IS NULL)
                    OR (late_outcome IS NOT NULL AND late_ended_at IS NOT NULL)
                )
            )
            """
        )
        connection.execute(
            "CREATE INDEX chat_requests_started_at_idx ON chat_requests(started_at)"
        )
        connection.execute(
            "CREATE INDEX chat_requests_outcome_started_at_idx "
            "ON chat_requests(outcome, started_at)"
        )
        connection.execute(
            "CREATE INDEX chat_requests_requested_model_idx "
            "ON chat_requests(requested_model_id, started_at)"
        )
        connection.execute(
            "CREATE INDEX chat_requests_final_provider_idx "
            "ON chat_requests(final_provider_id, started_at)"
        )
        connection.execute(
            "CREATE INDEX provider_attempts_request_ordinal_idx "
            "ON provider_attempts(request_id, attempt_ordinal)"
        )
        connection.execute(
            "CREATE INDEX provider_attempts_provider_model_idx "
            "ON provider_attempts(provider_id, model_id, started_at)"
        )
        connection.execute(
            "CREATE INDEX provider_attempts_outcome_started_at_idx "
            "ON provider_attempts(outcome, started_at)"
        )

    @staticmethod
    def _migrate_to_version_two(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            ALTER TABLE chat_requests ADD COLUMN lifecycle_state TEXT NOT NULL
                DEFAULT 'pending'
                CHECK (lifecycle_state IN ('pending', 'completed', 'incomplete'))
            """
        )
        connection.execute(
            "ALTER TABLE chat_requests ADD COLUMN incomplete_at TEXT"
        )
        connection.execute(
            """
            UPDATE chat_requests SET lifecycle_state = 'completed'
            WHERE outcome IS NOT NULL
            """
        )
        connection.execute(
            "CREATE INDEX chat_requests_lifecycle_worker_idx "
            "ON chat_requests(worker_instance_id, lifecycle_state, outcome)"
        )

    @staticmethod
    def _migrate_to_version_three(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                platform_role TEXT NOT NULL DEFAULT 'user'
                    CHECK (platform_role IN ('user', 'admin')),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'disabled')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE tenants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE tenant_memberships (
                tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'member')),
                created_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, user_id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL UNIQUE,
                csrf_token_hash TEXT NOT NULL,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY (tenant_id, user_id)
                    REFERENCES tenant_memberships(tenant_id, user_id)
                    ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE external_identities (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                issuer TEXT NOT NULL,
                subject TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (issuer, subject)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE auth_rate_limits (
                bucket_key TEXT PRIMARY KEY,
                window_started_at TEXT NOT NULL,
                attempt_count INTEGER NOT NULL CHECK (attempt_count >= 0)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE user_settings (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                tenant_id TEXT NOT NULL,
                preferred_model_id TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, tenant_id),
                FOREIGN KEY (tenant_id, user_id)
                    REFERENCES tenant_memberships(tenant_id, user_id)
                    ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            "CREATE INDEX sessions_user_expiry_idx ON sessions(user_id, expires_at)"
        )
        connection.execute(
            "CREATE INDEX memberships_user_idx ON tenant_memberships(user_id, tenant_id)"
        )
        connection.execute(
            "ALTER TABLE conversations ADD COLUMN owner_user_id TEXT "
            "REFERENCES users(id) ON DELETE CASCADE"
        )
        connection.execute(
            "ALTER TABLE conversations ADD COLUMN tenant_id TEXT "
            "REFERENCES tenants(id) ON DELETE CASCADE"
        )
        connection.execute(
            "CREATE INDEX conversations_owner_updated_idx "
            "ON conversations(tenant_id, owner_user_id, updated_at)"
        )
        connection.execute(
            "ALTER TABLE provider_attempts ADD COLUMN user_id TEXT "
            "REFERENCES users(id) ON DELETE SET NULL"
        )
        connection.execute(
            "ALTER TABLE provider_attempts ADD COLUMN tenant_id TEXT "
            "REFERENCES tenants(id) ON DELETE SET NULL"
        )
        connection.execute(
            "ALTER TABLE chat_requests ADD COLUMN user_id TEXT "
            "REFERENCES users(id) ON DELETE SET NULL"
        )
        connection.execute(
            "ALTER TABLE chat_requests ADD COLUMN tenant_id TEXT "
            "REFERENCES tenants(id) ON DELETE SET NULL"
        )
        connection.execute(
            "CREATE INDEX chat_requests_tenant_started_idx "
            "ON chat_requests(tenant_id, started_at)"
        )
        connection.execute(
            "CREATE INDEX provider_attempts_tenant_started_idx "
            "ON provider_attempts(tenant_id, started_at)"
        )

    @staticmethod
    def _migrate_to_version_four(connection: sqlite3.Connection) -> None:
        connection.execute(
            "ALTER TABLE users ADD COLUMN full_name TEXT NOT NULL DEFAULT ''"
        )
        connection.execute(
            "ALTER TABLE users ADD COLUMN phone_number TEXT"
        )
        connection.execute(
            "ALTER TABLE users ADD COLUMN terms_accepted_at TEXT"
        )
        connection.execute(
            "ALTER TABLE users ADD COLUMN terms_version TEXT"
        )
        connection.execute(
            "ALTER TABLE users ADD COLUMN privacy_version TEXT"
        )

    @staticmethod
    def _migrate_to_version_five(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE projects (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL
                    REFERENCES tenants(id) ON DELETE CASCADE,
                name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 120),
                project_key TEXT NOT NULL COLLATE NOCASE
                    CHECK (length(trim(project_key)) BETWEEN 2 AND 32),
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'archived')),
                created_by_user_id TEXT
                    REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (tenant_id, project_key)
            )
            """
        )
        connection.execute(
            "CREATE INDEX projects_tenant_status_updated_idx "
            "ON projects(tenant_id, status, updated_at)"
        )

    @staticmethod
    def _migrate_to_version_six(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE requirements (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                requirement_number INTEGER NOT NULL CHECK (requirement_number >= 1),
                requirement_key TEXT NOT NULL COLLATE NOCASE,
                title TEXT NOT NULL CHECK (length(trim(title)) BETWEEN 1 AND 160),
                description TEXT NOT NULL DEFAULT '',
                priority TEXT NOT NULL DEFAULT 'medium'
                    CHECK (priority IN ('low', 'medium', 'high', 'critical')),
                status TEXT NOT NULL DEFAULT 'draft'
                    CHECK (status IN ('draft', 'approved', 'deprecated')),
                source TEXT NOT NULL DEFAULT 'manual',
                created_by_user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (project_id, requirement_number),
                UNIQUE (project_id, requirement_key)
            )
            """
        )
        connection.execute(
            "CREATE INDEX requirements_project_status_updated_idx "
            "ON requirements(project_id, status, updated_at)"
        )
        connection.execute(
            "CREATE INDEX requirements_tenant_project_idx "
            "ON requirements(tenant_id, project_id)"
        )

    @staticmethod
    def _migrate_to_version_seven(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE acceptance_criteria (
                id TEXT PRIMARY KEY,
                requirement_id TEXT NOT NULL
                    REFERENCES requirements(id) ON DELETE CASCADE,
                project_id TEXT NOT NULL
                    REFERENCES projects(id) ON DELETE CASCADE,
                tenant_id TEXT NOT NULL
                    REFERENCES tenants(id) ON DELETE CASCADE,
                criterion_number INTEGER NOT NULL CHECK (criterion_number >= 1),
                criterion_key TEXT NOT NULL COLLATE NOCASE,
                given TEXT NOT NULL CHECK (length(trim(given)) BETWEEN 1 AND 3000),
                when_action TEXT NOT NULL
                    CHECK (length(trim(when_action)) BETWEEN 1 AND 3000),
                then_result TEXT NOT NULL
                    CHECK (length(trim(then_result)) BETWEEN 1 AND 3000),
                scenario_type TEXT NOT NULL DEFAULT 'positive'
                    CHECK (scenario_type IN ('positive', 'negative', 'boundary', 'exception')),
                status TEXT NOT NULL DEFAULT 'draft'
                    CHECK (status IN ('draft', 'approved')),
                created_by_user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (requirement_id, criterion_number),
                UNIQUE (requirement_id, criterion_key)
            )
            """
        )
        connection.execute(
            "CREATE INDEX acceptance_criteria_requirement_status_idx "
            "ON acceptance_criteria(requirement_id, status, criterion_number)"
        )
        connection.execute(
            "CREATE INDEX acceptance_criteria_tenant_project_idx "
            "ON acceptance_criteria(tenant_id, project_id)"
        )

    def create_user(
        self,
        user_id: UUID,
        tenant_id: UUID,
        email: str,
        password_hash: str,
        now: str,
        *,
        platform_role: str = "user",
        full_name: str = "",
        phone_number: str | None = None,
        terms_accepted_at: str | None = None,
        terms_version: str | None = None,
        privacy_version: str | None = None,
    ) -> str:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            assigned_role = platform_role
            if platform_role == "admin" and connection.execute(
                "SELECT 1 FROM users WHERE platform_role = 'admin' LIMIT 1"
            ).fetchone():
                assigned_role = "user"
            connection.execute(
                """
                INSERT INTO users (
                    id, email, password_hash, platform_role, created_at, updated_at,
                    full_name, phone_number, terms_accepted_at, terms_version,
                    privacy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(user_id),
                    email,
                    password_hash,
                    assigned_role,
                    now,
                    now,
                    full_name,
                    phone_number,
                    terms_accepted_at,
                    terms_version,
                    privacy_version,
                ),
            )
            connection.execute(
                "INSERT INTO tenants (id, name, created_at) VALUES (?, ?, ?)",
                (str(tenant_id), "Personal workspace", now),
            )
            connection.execute(
                """
                INSERT INTO tenant_memberships (tenant_id, user_id, role, created_at)
                VALUES (?, ?, 'owner', ?)
                """,
                (str(tenant_id), str(user_id), now),
            )
            connection.commit()
            return assigned_role
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_user_by_email(self, email: str) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT users.id, users.email, users.password_hash,
                    users.platform_role, users.status,
                    memberships.tenant_id, memberships.role AS tenant_role
                FROM users
                JOIN tenant_memberships AS memberships ON memberships.user_id = users.id
                WHERE users.email = ?
                ORDER BY memberships.created_at
                LIMIT 1
                """,
                (email,),
            ).fetchone()

    def get_user_by_id(self, user_id: UUID) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT users.id, users.email, users.password_hash,
                    users.platform_role, users.status,
                    memberships.tenant_id, memberships.role AS tenant_role
                FROM users
                JOIN tenant_memberships AS memberships ON memberships.user_id = users.id
                WHERE users.id = ?
                ORDER BY memberships.created_at
                LIMIT 1
                """,
                (str(user_id),),
            ).fetchone()

    def has_platform_admin(self) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM users WHERE platform_role = 'admin' LIMIT 1"
            ).fetchone()
        return row is not None

    def consume_auth_rate_limit(
        self,
        bucket_key: str,
        now: str,
        window_started_at: str,
        limit: int,
    ) -> bool:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM auth_rate_limits WHERE window_started_at <= ?",
                (window_started_at,),
            )
            row = connection.execute(
                "SELECT window_started_at, attempt_count FROM auth_rate_limits "
                "WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO auth_rate_limits "
                    "(bucket_key, window_started_at, attempt_count) VALUES (?, ?, 1)",
                    (bucket_key, now),
                )
                connection.commit()
                return True
            if row["window_started_at"] <= window_started_at:
                connection.execute(
                    "UPDATE auth_rate_limits SET window_started_at = ?, attempt_count = 1 "
                    "WHERE bucket_key = ?",
                    (now, bucket_key),
                )
                connection.commit()
                return True
            if row["attempt_count"] >= limit:
                connection.rollback()
                return False
            connection.execute(
                "UPDATE auth_rate_limits SET attempt_count = attempt_count + 1 "
                "WHERE bucket_key = ?",
                (bucket_key,),
            )
            connection.commit()
            return True
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def create_session(
        self,
        session_id: UUID,
        token_hash: str,
        csrf_token_hash: str,
        user_id: UUID,
        tenant_id: UUID,
        created_at: str,
        expires_at: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    id, token_hash, csrf_token_hash, user_id, tenant_id,
                    created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id),
                    token_hash,
                    csrf_token_hash,
                    str(user_id),
                    str(tenant_id),
                    created_at,
                    expires_at,
                ),
            )

    def get_session(self, token_hash: str, now: str) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT sessions.id AS session_id, sessions.user_id,
                    sessions.tenant_id, sessions.csrf_token_hash,
                    users.email, users.platform_role, memberships.role AS tenant_role
                FROM sessions
                JOIN users ON users.id = sessions.user_id
                JOIN tenant_memberships AS memberships
                    ON memberships.user_id = sessions.user_id
                    AND memberships.tenant_id = sessions.tenant_id
                WHERE sessions.token_hash = ?
                    AND sessions.revoked_at IS NULL
                    AND sessions.expires_at > ?
                    AND users.status = 'active'
                """,
                (token_hash, now),
            ).fetchone()

    def revoke_session(self, token_hash: str, now: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE sessions SET revoked_at = ? "
                "WHERE token_hash = ? AND revoked_at IS NULL",
                (now, token_hash),
            )

    def revoke_user_sessions(self, user_id: UUID, now: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE sessions SET revoked_at = ? "
                "WHERE user_id = ? AND revoked_at IS NULL",
                (now, str(user_id)),
            )

    def update_session_csrf(self, session_id: UUID, csrf_token_hash: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE sessions SET csrf_token_hash = ? "
                "WHERE id = ? AND revoked_at IS NULL",
                (csrf_token_hash, str(session_id)),
            )

    def update_user_password(
        self,
        user_id: UUID,
        password_hash: str,
        now: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (password_hash, now, str(user_id)),
            )

    def delete_user(self, user_id: UUID) -> None:
        with self._connection() as connection:
            personal_tenants = connection.execute(
                """
                SELECT memberships.tenant_id
                FROM tenant_memberships AS memberships
                WHERE memberships.user_id = ? AND memberships.role = 'owner'
                    AND (SELECT COUNT(*) FROM tenant_memberships
                        WHERE tenant_id = memberships.tenant_id) = 1
                """,
                (str(user_id),),
            ).fetchall()
            connection.execute(
                "DELETE FROM conversations WHERE owner_user_id = ?",
                (str(user_id),),
            )
            for tenant in personal_tenants:
                connection.execute(
                    "DELETE FROM tenants WHERE id = ?",
                    (tenant["tenant_id"],),
                )
            connection.execute("DELETE FROM users WHERE id = ?", (str(user_id),))

    def get_user_preferred_model(
        self,
        user_id: UUID,
        tenant_id: UUID,
    ) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT preferred_model_id FROM user_settings "
                "WHERE user_id = ? AND tenant_id = ?",
                (str(user_id), str(tenant_id)),
            ).fetchone()
        return row["preferred_model_id"] if row is not None else None

    def set_user_preferred_model(
        self,
        user_id: UUID,
        tenant_id: UUID,
        model_id: str | None,
        now: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO user_settings (user_id, tenant_id, preferred_model_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, tenant_id) DO UPDATE SET
                    preferred_model_id = excluded.preferred_model_id,
                    updated_at = excluded.updated_at
                """,
                (str(user_id), str(tenant_id), model_id, now),
            )

    def get_user_usage(self, user_id: UUID, tenant_id: UUID) -> list[sqlite3.Row]:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT provider_id, model_id, COUNT(*) AS attempts,
                    SUM(CASE WHEN late_outcome IS NOT NULL
                        THEN late_prompt_tokens ELSE prompt_tokens END) AS prompt_tokens,
                    SUM(CASE WHEN late_outcome IS NOT NULL
                        THEN late_completion_tokens ELSE completion_tokens END)
                        AS completion_tokens,
                    SUM(CASE WHEN late_outcome IS NOT NULL
                        THEN late_total_tokens ELSE total_tokens END) AS total_tokens
                FROM provider_attempts
                WHERE user_id = ? AND tenant_id = ?
                GROUP BY provider_id, model_id
                ORDER BY provider_id, model_id
                """,
                (str(user_id), str(tenant_id)),
            ).fetchall()

    def record_request_event(self, event: ChatRequestEvent) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO chat_requests (
                    request_id, worker_instance_id, requested_model_id,
                    requested_provider_id, final_model_id, final_provider_id,
                    outcome, status_code, fallback_used, started_at, ended_at,
                    duration_ms, error_category, lifecycle_state, user_id, tenant_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?)
                ON CONFLICT(request_id) DO UPDATE SET
                    requested_model_id = excluded.requested_model_id,
                    requested_provider_id = excluded.requested_provider_id,
                    final_model_id = excluded.final_model_id,
                    final_provider_id = excluded.final_provider_id,
                    outcome = excluded.outcome,
                    status_code = excluded.status_code,
                    fallback_used = excluded.fallback_used,
                    started_at = excluded.started_at,
                    ended_at = excluded.ended_at,
                    duration_ms = excluded.duration_ms,
                    error_category = excluded.error_category,
                    lifecycle_state = 'completed',
                    incomplete_at = NULL,
                    user_id = excluded.user_id,
                    tenant_id = excluded.tenant_id
                WHERE chat_requests.outcome IS NULL
                    AND chat_requests.worker_instance_id = excluded.worker_instance_id
                    AND chat_requests.lifecycle_state IN ('pending', 'incomplete')
                    AND (chat_requests.user_id IS NULL OR chat_requests.user_id = excluded.user_id)
                    AND (chat_requests.tenant_id IS NULL OR chat_requests.tenant_id = excluded.tenant_id)
                """,
                (
                    str(event.request_id),
                    event.worker_instance_id,
                    event.requested_model_id,
                    event.requested_provider_id,
                    event.final_model_id,
                    event.final_provider_id,
                    event.outcome.value,
                    event.status_code,
                    int(event.fallback_used),
                    event.started_at.isoformat(),
                    event.ended_at.isoformat(),
                    event.duration_ms,
                    event.error_category,
                    str(event.user_id) if event.user_id is not None else None,
                    str(event.tenant_id) if event.tenant_id is not None else None,
                ),
            )
            if cursor.rowcount == 0:
                existing = connection.execute(
                    "SELECT worker_instance_id, user_id, tenant_id FROM chat_requests "
                    "WHERE request_id = ?",
                    (str(event.request_id),),
                ).fetchone()
                if (
                    existing is None
                    or existing["worker_instance_id"] != event.worker_instance_id
                    or existing["user_id"] not in (None, str(event.user_id))
                    or existing["tenant_id"] not in (None, str(event.tenant_id))
                ):
                    raise ValueError("Request event does not match its stored request.")

    def reconcile_incomplete_requests(
        self,
        worker_instance_id: str,
        active_request_ids: frozenset[UUID],
    ) -> int:
        active_ids = {str(request_id) for request_id in active_request_ids}
        incomplete_at = datetime.now(UTC).isoformat()
        reconciled = 0
        with self._connection() as connection:
            placeholders = connection.execute(
                """
                SELECT request_id FROM chat_requests
                WHERE worker_instance_id = ?
                    AND lifecycle_state = 'pending'
                    AND outcome IS NULL
                """,
                (worker_instance_id,),
            ).fetchall()
            for row in placeholders:
                request_id = row["request_id"]
                if request_id in active_ids:
                    continue
                cursor = connection.execute(
                    """
                    UPDATE chat_requests
                    SET lifecycle_state = 'incomplete', incomplete_at = ?
                    WHERE request_id = ?
                        AND worker_instance_id = ?
                        AND lifecycle_state = 'pending'
                        AND outcome IS NULL
                    """,
                    (incomplete_at, request_id, worker_instance_id),
                )
                reconciled += cursor.rowcount
        return reconciled

    def record_attempt_event(self, event: ProviderAttemptEvent) -> None:
        with self._connection() as connection:
            request_id = str(event.request_id)
            connection.execute(
                """
                INSERT INTO chat_requests (
                    request_id, worker_instance_id, user_id, tenant_id
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(request_id) DO NOTHING
                """,
                (
                    request_id,
                    event.worker_instance_id,
                    str(event.user_id) if event.user_id is not None else None,
                    str(event.tenant_id) if event.tenant_id is not None else None,
                ),
            )
            request = connection.execute(
                "SELECT worker_instance_id, user_id, tenant_id FROM chat_requests "
                "WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if (
                request is None
                or request["worker_instance_id"] != event.worker_instance_id
                or request["user_id"] not in (None, str(event.user_id))
                or request["tenant_id"] not in (None, str(event.tenant_id))
            ):
                raise ValueError("Attempt event does not match its stored request.")

            if event.outcome in (
                AttemptOutcome.LATE_COMPLETED,
                AttemptOutcome.LATE_FAILED,
            ):
                prompt, completion, total, source = _usage_values(event)
                cursor = connection.execute(
                    """
                    UPDATE provider_attempts SET
                        late_outcome = ?,
                        late_ended_at = ?,
                        late_duration_ms = ?,
                        late_error_category = ?,
                        late_status_code = ?,
                        late_prompt_tokens = ?,
                        late_completion_tokens = ?,
                        late_total_tokens = ?,
                        late_usage_source = ?
                    WHERE attempt_id = ?
                        AND request_id = ?
                        AND late_outcome IS NULL
                        AND outcome IN (?, ?)
                    """,
                    (
                        event.outcome.value,
                        event.ended_at.isoformat(),
                        event.duration_ms,
                        event.error_category,
                        event.status_code,
                        prompt,
                        completion,
                        total,
                        source,
                        str(event.attempt_id),
                        request_id,
                        AttemptOutcome.DEADLINE_EXCEEDED.value,
                        AttemptOutcome.CANCELLED.value,
                    ),
                )
                if cursor.rowcount == 0:
                    existing = connection.execute(
                        """
                        SELECT request_id, worker_instance_id, outcome, late_outcome
                        FROM provider_attempts WHERE attempt_id = ?
                        """,
                        (str(event.attempt_id),),
                    ).fetchone()
                    if (
                        existing is None
                        or existing["request_id"] != request_id
                        or existing["worker_instance_id"] != event.worker_instance_id
                    ):
                        raise ValueError("Late completion has no stored provider attempt.")
                    if (
                        existing["late_outcome"] is None
                        and existing["outcome"]
                        not in (
                            AttemptOutcome.DEADLINE_EXCEEDED.value,
                            AttemptOutcome.CANCELLED.value,
                        )
                    ):
                        raise ValueError("Late completion does not match an abandoned attempt.")
                return

            prompt, completion, total, source = _usage_values(event)
            cursor = connection.execute(
                """
                INSERT INTO provider_attempts (
                    attempt_id, request_id, worker_instance_id, provider_id,
                    model_id, candidate_ordinal, candidate_type, attempt_ordinal,
                    retry_ordinal, started_at, ended_at, duration_ms, outcome,
                    error_category, status_code, prompt_tokens, completion_tokens,
                    total_tokens, usage_source, user_id, tenant_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(attempt_id) DO NOTHING
                """,
                (
                    str(event.attempt_id),
                    request_id,
                    event.worker_instance_id,
                    event.provider_id,
                    event.model_id,
                    event.candidate_ordinal,
                    event.candidate_type,
                    event.attempt_ordinal,
                    event.retry_ordinal,
                    event.started_at.isoformat(),
                    event.ended_at.isoformat(),
                    event.duration_ms,
                    event.outcome.value,
                    event.error_category,
                    event.status_code,
                    prompt,
                    completion,
                    total,
                    source,
                    str(event.user_id) if event.user_id is not None else None,
                    str(event.tenant_id) if event.tenant_id is not None else None,
                ),
            )
            if cursor.rowcount == 0:
                existing = connection.execute(
                    "SELECT request_id, worker_instance_id FROM provider_attempts "
                    "WHERE attempt_id = ?",
                    (str(event.attempt_id),),
                ).fetchone()
                if (
                    existing is None
                    or existing["request_id"] != request_id
                    or existing["worker_instance_id"] != event.worker_instance_id
                ):
                    raise ValueError("Attempt ID is already associated with another request.")

    def create_project(
        self,
        project_id: UUID,
        tenant_id: UUID,
        name: str,
        project_key: str,
        description: str,
        created_by_user_id: UUID,
        now: str,
    ) -> sqlite3.Row:
        with self._connection() as connection:
            membership = connection.execute(
                "SELECT 1 FROM tenant_memberships "
                "WHERE tenant_id = ? AND user_id = ?",
                (str(tenant_id), str(created_by_user_id)),
            ).fetchone()
            if membership is None:
                raise LookupError("Project creator is not a member of this organization.")

            connection.execute(
                """
                INSERT INTO projects (
                    id, tenant_id, name, project_key, description,
                    created_by_user_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(project_id),
                    str(tenant_id),
                    name.strip(),
                    project_key.strip().upper(),
                    description,
                    str(created_by_user_id),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ? AND tenant_id = ?",
                (str(project_id), str(tenant_id)),
            ).fetchone()
            assert row is not None
            return row

    def list_projects(
        self,
        tenant_id: UUID,
        *,
        include_archived: bool = False,
    ) -> list[sqlite3.Row]:
        with self._connection() as connection:
            if include_archived:
                return connection.execute(
                    "SELECT * FROM projects WHERE tenant_id = ? "
                    "ORDER BY updated_at DESC, name COLLATE NOCASE",
                    (str(tenant_id),),
                ).fetchall()
            return connection.execute(
                "SELECT * FROM projects WHERE tenant_id = ? AND status = 'active' "
                "ORDER BY updated_at DESC, name COLLATE NOCASE",
                (str(tenant_id),),
            ).fetchall()

    def get_project(
        self,
        project_id: UUID,
        tenant_id: UUID,
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                "SELECT * FROM projects WHERE id = ? AND tenant_id = ?",
                (str(project_id), str(tenant_id)),
            ).fetchone()

    def update_project(
        self,
        project_id: UUID,
        tenant_id: UUID,
        *,
        name: str,
        project_key: str,
        description: str,
        now: str,
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE projects
                SET name = ?, project_key = ?, description = ?, updated_at = ?
                WHERE id = ? AND tenant_id = ? AND status = 'active'
                """,
                (
                    name.strip(),
                    project_key.strip().upper(),
                    description,
                    now,
                    str(project_id),
                    str(tenant_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
            return connection.execute(
                "SELECT * FROM projects WHERE id = ? AND tenant_id = ?",
                (str(project_id), str(tenant_id)),
            ).fetchone()

    def archive_project(
        self,
        project_id: UUID,
        tenant_id: UUID,
        now: str,
    ) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE projects SET status = 'archived', updated_at = ? "
                "WHERE id = ? AND tenant_id = ? AND status = 'active'",
                (now, str(project_id), str(tenant_id)),
            )
            return cursor.rowcount == 1

    def create_requirement(
        self, requirement_id: UUID, project_id: UUID, tenant_id: UUID,
        title: str, description: str, priority: str, source: str,
        created_by_user_id: UUID, now: str,
    ) -> sqlite3.Row:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            project = connection.execute(
                "SELECT project_key FROM projects "
                "WHERE id = ? AND tenant_id = ? AND status = 'active'",
                (str(project_id), str(tenant_id)),
            ).fetchone()
            if project is None:
                raise LookupError("Active project not found.")
            membership = connection.execute(
                "SELECT 1 FROM tenant_memberships WHERE tenant_id = ? AND user_id = ?",
                (str(tenant_id), str(created_by_user_id)),
            ).fetchone()
            if membership is None:
                raise LookupError("Requirement creator is not a member of this organization.")
            number = connection.execute(
                "SELECT COALESCE(MAX(requirement_number), 0) + 1 "
                "FROM requirements WHERE project_id = ?",
                (str(project_id),),
            ).fetchone()[0]
            key = f"{project['project_key']}-REQ-{number:04d}"
            connection.execute(
                """
                INSERT INTO requirements (
                    id, project_id, tenant_id, requirement_number, requirement_key,
                    title, description, priority, source, created_by_user_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(requirement_id), str(project_id), str(tenant_id), number,
                    key, title.strip(), description, priority, source.strip(),
                    str(created_by_user_id), now, now,
                ),
            )
            row = connection.execute(
                """
                SELECT requirements.*, projects.project_key
                FROM requirements JOIN projects ON projects.id = requirements.project_id
                WHERE requirements.id = ? AND requirements.tenant_id = ?
                """,
                (str(requirement_id), str(tenant_id)),
            ).fetchone()
            connection.commit()
            assert row is not None
            return row
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def list_requirements(self, project_id: UUID, tenant_id: UUID) -> list[sqlite3.Row]:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT requirements.*, projects.project_key
                FROM requirements JOIN projects ON projects.id = requirements.project_id
                WHERE requirements.project_id = ? AND requirements.tenant_id = ?
                    AND projects.tenant_id = ? AND projects.status = 'active'
                ORDER BY requirements.requirement_number
                """,
                (str(project_id), str(tenant_id), str(tenant_id)),
            ).fetchall()

    def get_requirement(
        self, requirement_id: UUID, project_id: UUID, tenant_id: UUID
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT requirements.*, projects.project_key
                FROM requirements JOIN projects ON projects.id = requirements.project_id
                WHERE requirements.id = ? AND requirements.project_id = ?
                    AND requirements.tenant_id = ? AND projects.tenant_id = ?
                    AND projects.status = 'active'
                """,
                (str(requirement_id), str(project_id), str(tenant_id), str(tenant_id)),
            ).fetchone()

    def update_requirement(
        self, requirement_id: UUID, project_id: UUID, tenant_id: UUID, *,
        title: str, description: str, priority: str, status: str,
        source: str, now: str,
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE requirements
                SET title = ?, description = ?, priority = ?, status = ?,
                    source = ?, updated_at = ?
                WHERE id = ? AND project_id = ? AND tenant_id = ?
                    AND EXISTS (
                        SELECT 1 FROM projects
                        WHERE projects.id = requirements.project_id
                            AND projects.tenant_id = requirements.tenant_id
                            AND projects.status = 'active'
                    )
                """,
                (
                    title.strip(), description, priority, status, source.strip(),
                    now, str(requirement_id), str(project_id), str(tenant_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
            return connection.execute(
                """
                SELECT requirements.*, projects.project_key
                FROM requirements JOIN projects ON projects.id = requirements.project_id
                WHERE requirements.id = ? AND requirements.project_id = ?
                    AND requirements.tenant_id = ?
                """,
                (str(requirement_id), str(project_id), str(tenant_id)),
            ).fetchone()

    def create_acceptance_criterion(
        self,
        criterion_id: UUID,
        requirement_id: UUID,
        project_id: UUID,
        tenant_id: UUID,
        given: str,
        when_action: str,
        then_result: str,
        scenario_type: str,
        created_by_user_id: UUID,
        now: str,
    ) -> sqlite3.Row:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            requirement = connection.execute(
                """
                SELECT r.requirement_key
                FROM requirements r
                JOIN projects p ON p.id = r.project_id
                WHERE r.id = ? AND r.project_id = ? AND r.tenant_id = ?
                    AND p.tenant_id = ? AND p.status = 'active'
                    AND r.status != 'deprecated'
                """,
                (
                    str(requirement_id), str(project_id),
                    str(tenant_id), str(tenant_id),
                ),
            ).fetchone()
            if requirement is None:
                raise LookupError(
                    "Active project and non-deprecated requirement not found."
                )

            membership = connection.execute(
                "SELECT 1 FROM tenant_memberships WHERE tenant_id = ? AND user_id = ?",
                (str(tenant_id), str(created_by_user_id)),
            ).fetchone()
            if membership is None:
                raise LookupError(
                    "Acceptance criterion creator is not a member of this organization."
                )

            number = connection.execute(
                """
                SELECT COALESCE(MAX(criterion_number), 0) + 1
                FROM acceptance_criteria WHERE requirement_id = ?
                """,
                (str(requirement_id),),
            ).fetchone()[0]
            key = f"{requirement['requirement_key']}-AC-{number:04d}"

            connection.execute(
                """
                INSERT INTO acceptance_criteria (
                    id, requirement_id, project_id, tenant_id,
                    criterion_number, criterion_key, given, when_action,
                    then_result, scenario_type, created_by_user_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(criterion_id), str(requirement_id), str(project_id),
                    str(tenant_id), number, key, given.strip(),
                    when_action.strip(), then_result.strip(), scenario_type,
                    str(created_by_user_id), now, now,
                ),
            )
            row = connection.execute(
                """
                SELECT * FROM acceptance_criteria
                WHERE id = ? AND requirement_id = ? AND tenant_id = ?
                """,
                (str(criterion_id), str(requirement_id), str(tenant_id)),
            ).fetchone()
            connection.commit()
            assert row is not None
            return row
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def list_acceptance_criteria(
        self, requirement_id: UUID, project_id: UUID, tenant_id: UUID
    ) -> list[sqlite3.Row]:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT ac.*
                FROM acceptance_criteria ac
                JOIN requirements r ON r.id = ac.requirement_id
                JOIN projects p ON p.id = ac.project_id
                WHERE ac.requirement_id = ? AND ac.project_id = ?
                    AND ac.tenant_id = ? AND r.project_id = p.id
                    AND r.tenant_id = p.tenant_id
                    AND p.status = 'active'
                ORDER BY ac.criterion_number
                """,
                (str(requirement_id), str(project_id), str(tenant_id)),
            ).fetchall()

    def get_acceptance_criterion(
        self,
        criterion_id: UUID,
        requirement_id: UUID,
        project_id: UUID,
        tenant_id: UUID,
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT ac.*
                FROM acceptance_criteria ac
                JOIN requirements r ON r.id = ac.requirement_id
                JOIN projects p ON p.id = ac.project_id
                WHERE ac.id = ? AND ac.requirement_id = ?
                    AND ac.project_id = ? AND ac.tenant_id = ?
                    AND r.project_id = p.id AND r.tenant_id = p.tenant_id
                    AND p.status = 'active'
                """,
                (
                    str(criterion_id), str(requirement_id),
                    str(project_id), str(tenant_id),
                ),
            ).fetchone()

    def update_acceptance_criterion(
        self,
        criterion_id: UUID,
        requirement_id: UUID,
        project_id: UUID,
        tenant_id: UUID,
        *,
        given: str,
        when_action: str,
        then_result: str,
        scenario_type: str,
        status: str,
        now: str,
    ) -> sqlite3.Row | None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE acceptance_criteria
                SET given = ?, when_action = ?, then_result = ?,
                    scenario_type = ?, status = ?, updated_at = ?
                WHERE id = ? AND requirement_id = ?
                    AND project_id = ? AND tenant_id = ?
                    AND EXISTS (
                        SELECT 1
                        FROM requirements r
                        JOIN projects p ON p.id = r.project_id
                        WHERE r.id = acceptance_criteria.requirement_id
                            AND r.project_id = acceptance_criteria.project_id
                            AND r.tenant_id = acceptance_criteria.tenant_id
                            AND r.status != 'deprecated'
                            AND p.status = 'active'
                    )
                """,
                (
                    given.strip(), when_action.strip(), then_result.strip(),
                    scenario_type, status, now, str(criterion_id),
                    str(requirement_id), str(project_id), str(tenant_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
            return connection.execute(
                """
                SELECT * FROM acceptance_criteria
                WHERE id = ? AND requirement_id = ?
                    AND project_id = ? AND tenant_id = ?
                """,
                (
                    str(criterion_id), str(requirement_id),
                    str(project_id), str(tenant_id),
                ),
            ).fetchone()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def delete_conversations(
        self,
        tenant_id: UUID,
        owner_user_id: UUID,
        exclude_conversation_id: UUID | None = None,
    ) -> int:
        with self._connection() as connection:
            if exclude_conversation_id is not None:
                cursor = connection.execute(
                    """DELETE FROM conversations
                       WHERE tenant_id = ?
                         AND owner_user_id = ?
                         AND id != ?""",
                    (
                        str(tenant_id),
                        str(owner_user_id),
                        str(exclude_conversation_id),
                    ),
                )
            else:
                cursor = connection.execute(
                    "DELETE FROM conversations WHERE tenant_id = ? AND owner_user_id = ?",
                    (str(tenant_id), str(owner_user_id)),
                )
            return cursor.rowcount

    def delete_messages_from(
        self,
        conversation_id: UUID,
        message_id: int,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> int | None:
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT id FROM conversations WHERE id = ? AND tenant_id = ? AND owner_user_id = ?",
                (str(conversation_id), str(tenant_id), str(owner_user_id)),
            ).fetchone()
            if conversation is None:
                return None

            target = connection.execute(
                "SELECT role FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, str(conversation_id)),
            ).fetchone()
            if target is None or target["role"] != "user":
                return None

            cursor = connection.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND id >= ?",
                (str(conversation_id), message_id),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (datetime.now(UTC).isoformat(), str(conversation_id)),
            )
            return cursor.rowcount

    def list_conversations(
        self,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> list[ConversationResponse]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE tenant_id = ? AND owner_user_id = ? "
                "ORDER BY updated_at DESC",
                (str(tenant_id), str(owner_user_id)),
            ).fetchall()
        return [ConversationResponse.model_validate(dict(row)) for row in rows]

    def get_conversation(
        self,
        conversation_id: UUID,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> ConversationResponse | None:
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE id = ? AND tenant_id = ? AND owner_user_id = ?",
                (str(conversation_id), str(tenant_id), str(owner_user_id)),
            ).fetchone()
            if conversation is None:
                return None
            messages = connection.execute(
                "SELECT id, role, content, model_id, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id",
                (str(conversation_id),),
            ).fetchall()
        return ConversationResponse(
            **dict(conversation),
            messages=[MessageResponse.model_validate(dict(message)) for message in messages],
        )

    def create_conversation(
        self,
        conversation_id: UUID,
        title: str,
        now: str,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations (
                    id, title, created_at, updated_at, tenant_id, owner_user_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(conversation_id),
                    title,
                    now,
                    now,
                    str(tenant_id),
                    str(owner_user_id),
                ),
            )

    def add_message(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        model_id: str | None,
        now: str,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> int:
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT 1 FROM conversations "
                "WHERE id = ? AND tenant_id = ? AND owner_user_id = ?",
                (str(conversation_id), str(tenant_id), str(owner_user_id)),
            ).fetchone()
            if conversation is None:
                raise LookupError("Conversation not found.")
            cursor = connection.execute(
                "INSERT INTO messages (conversation_id, role, content, model_id, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(conversation_id), role, content, model_id, now),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? "
                "WHERE id = ? AND tenant_id = ? AND owner_user_id = ?",
                (now, str(conversation_id), str(tenant_id), str(owner_user_id)),
            )
            return int(cursor.lastrowid)

    def update_title_if_default(
        self,
        conversation_id: UUID,
        title: str,
        tenant_id: UUID,
        owner_user_id: UUID,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE conversations SET title = ? "
                "WHERE id = ? AND tenant_id = ? AND owner_user_id = ? "
                "AND title = 'New conversation'",
                (title[:120], str(conversation_id), str(tenant_id), str(owner_user_id)),
            )


def _sql_values(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _usage_values(
    event: ProviderAttemptEvent,
) -> tuple[int | None, int | None, int | None, str | None]:
    return (
        event.prompt_tokens,
        event.completion_tokens,
        event.total_tokens,
        event.usage_source.value if event.usage_source is not None else None,
    )
