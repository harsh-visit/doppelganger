import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from app.database import Database
from app.instrumentation import (
    AttemptOutcome,
    ChatRequestEvent,
    ProviderAttemptEvent,
    RequestOutcome,
)
from app.providers.base import UsageSource

_STARTED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def make_database(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'observability.db'}")
    database.initialize()
    return database


def make_request_event(
    request_id,
    *,
    outcome: RequestOutcome = RequestOutcome.SUCCEEDED,
    worker_instance_id: str = "worker-1",
    user_id=None,
    tenant_id=None,
) -> ChatRequestEvent:
    return ChatRequestEvent(
        request_id=request_id,
        worker_instance_id=worker_instance_id,
        outcome=outcome,
        started_at=_STARTED_AT,
        ended_at=_STARTED_AT + timedelta(seconds=2),
        duration_ms=2000.0,
        requested_model_id="provider/model",
        requested_provider_id="provider",
        final_model_id="provider/model",
        final_provider_id="provider",
        fallback_used=False,
        error_category=None,
        status_code=(
            504 if outcome is RequestOutcome.DEADLINE_EXCEEDED else 200
        ),
        user_id=user_id,
        tenant_id=tenant_id,
    )


def make_attempt_event(
    request_id,
    *,
    attempt_id=None,
    outcome: AttemptOutcome = AttemptOutcome.SUCCEEDED,
    worker_instance_id: str = "worker-1",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    usage_source: UsageSource | None = None,
    user_id=None,
    tenant_id=None,
) -> ProviderAttemptEvent:
    return ProviderAttemptEvent(
        attempt_id=attempt_id or uuid4(),
        request_id=request_id,
        worker_instance_id=worker_instance_id,
        provider_id="provider",
        model_id="provider/model",
        candidate_ordinal=1,
        candidate_type="primary",
        attempt_ordinal=1,
        retry_ordinal=0,
        outcome=outcome,
        started_at=_STARTED_AT,
        ended_at=_STARTED_AT + timedelta(seconds=1),
        duration_ms=1000.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        usage_source=usage_source,
        user_id=user_id,
        tenant_id=tenant_id,
    )


def test_migration_preserves_existing_conversations_and_is_idempotent(tmp_path) -> None:
    path = tmp_path / "legacy.db"
    conversation_id = str(uuid4())
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                model_id TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        connection.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?)",
            (conversation_id, "Saved conversation", "created", "updated"),
        )
        connection.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (?, 'user', 'saved message', 'created')",
            (conversation_id,),
        )

    database = Database(f"sqlite:///{path}")
    database.initialize()
    database.initialize()

    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 7
        assert connection.execute(
            "SELECT title FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()[0] == "Saved conversation"
        assert connection.execute(
            "SELECT content FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()[0] == "saved message"
        assert tuple(
            connection.execute(
                "SELECT owner_user_id, tenant_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        ) == (None, None)
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chat_requests'"
        ).fetchone() is not None
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'provider_attempts'"
        ).fetchone() is not None


def test_migration_rejects_a_database_from_a_newer_schema_version(tmp_path) -> None:
    database = make_database(tmp_path)
    with database._connection() as connection:
        connection.execute("PRAGMA user_version = 8")

    with pytest.raises(RuntimeError, match="newer than supported"):
        database.initialize()


def test_version_one_migration_adds_reconciliation_state(tmp_path) -> None:
    path = tmp_path / "version-one.db"
    database = Database(f"sqlite:///{path}")
    terminal_id = str(uuid4())
    placeholder_id = str(uuid4())
    connection = database.connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE messages (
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
        Database._migrate_to_version_one(connection)
        connection.execute(
            """
            INSERT INTO chat_requests (
                request_id, worker_instance_id, outcome, status_code,
                fallback_used, started_at, ended_at, duration_ms
            ) VALUES (?, 'worker-1', 'succeeded', 200, 0, 'start', 'end', 1)
            """,
            (terminal_id,),
        )
        connection.execute(
            "INSERT INTO chat_requests (request_id, worker_instance_id) "
            "VALUES (?, 'worker-1')",
            (placeholder_id,),
        )
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()

    database.initialize()

    with database._connection() as migrated:
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == 7
        terminal = migrated.execute(
            "SELECT lifecycle_state, outcome FROM chat_requests WHERE request_id = ?",
            (terminal_id,),
        ).fetchone()
        placeholder = migrated.execute(
            "SELECT lifecycle_state, outcome FROM chat_requests WHERE request_id = ?",
            (placeholder_id,),
        ).fetchone()

    assert tuple(terminal) == ("completed", RequestOutcome.SUCCEEDED.value)
    assert tuple(placeholder) == ("pending", None)


def test_request_attempt_and_late_completion_persistence_are_idempotent(
    tmp_path,
) -> None:
    database = make_database(tmp_path)
    request_id = uuid4()
    attempt_id = uuid4()
    timed_out = make_attempt_event(
        request_id,
        attempt_id=attempt_id,
        outcome=AttemptOutcome.DEADLINE_EXCEEDED,
    )
    database.record_attempt_event(timed_out)
    terminal_request = make_request_event(
        request_id,
        outcome=RequestOutcome.DEADLINE_EXCEEDED,
    )
    database.record_request_event(terminal_request)
    database.record_request_event(
        make_request_event(request_id, outcome=RequestOutcome.SUCCEEDED)
    )
    database.record_attempt_event(timed_out)

    late_result = replace(
        timed_out,
        outcome=AttemptOutcome.LATE_COMPLETED,
        ended_at=_STARTED_AT + timedelta(seconds=5),
        duration_ms=5000.0,
        prompt_tokens=17,
        usage_source=UsageSource.UNKNOWN,
    )
    database.record_attempt_event(late_result)
    database.record_attempt_event(replace(late_result, prompt_tokens=99))

    with database._connection() as connection:
        request = connection.execute(
            "SELECT outcome, status_code FROM chat_requests WHERE request_id = ?",
            (str(request_id),),
        ).fetchone()
        attempt = connection.execute(
            """
            SELECT outcome, prompt_tokens, completion_tokens, total_tokens,
                late_outcome, late_prompt_tokens, late_completion_tokens,
                late_total_tokens, late_usage_source
            FROM provider_attempts WHERE attempt_id = ?
            """,
            (str(attempt_id),),
        ).fetchone()
        counts = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM chat_requests WHERE request_id = ?),
                (SELECT COUNT(*) FROM provider_attempts WHERE attempt_id = ?)
            """,
            (str(request_id), str(attempt_id)),
        ).fetchone()
        orphan_count = connection.execute(
            """
            SELECT COUNT(*) FROM provider_attempts AS attempts
            LEFT JOIN chat_requests AS requests
                ON requests.request_id = attempts.request_id
            WHERE requests.request_id IS NULL
            """
        ).fetchone()[0]

    assert request["outcome"] == RequestOutcome.DEADLINE_EXCEEDED.value
    assert request["status_code"] == 504
    assert attempt["outcome"] == AttemptOutcome.DEADLINE_EXCEEDED.value
    assert attempt["prompt_tokens"] is None
    assert attempt["completion_tokens"] is None
    assert attempt["total_tokens"] is None
    assert attempt["late_outcome"] == AttemptOutcome.LATE_COMPLETED.value
    assert attempt["late_prompt_tokens"] == 17
    assert attempt["late_completion_tokens"] is None
    assert attempt["late_total_tokens"] is None
    assert attempt["late_usage_source"] == UsageSource.UNKNOWN.value
    assert tuple(counts) == (1, 1)
    assert orphan_count == 0


def test_reconciliation_skips_active_requests_and_accepts_delayed_terminal_event(
    tmp_path,
) -> None:
    database = make_database(tmp_path)
    active_request_id = uuid4()
    lost_request_id = uuid4()
    completed_request_id = uuid4()
    for request_id in (active_request_id, lost_request_id, completed_request_id):
        database.record_attempt_event(make_attempt_event(request_id))
    database.record_request_event(make_request_event(completed_request_id))

    assert (
        database.reconcile_incomplete_requests(
            "worker-1",
            frozenset({active_request_id}),
        )
        == 1
    )
    with database._connection() as connection:
        rows = {
            row["request_id"]: row
            for row in connection.execute(
                """
                SELECT request_id, lifecycle_state, outcome, incomplete_at
                FROM chat_requests
                """
            )
        }

    assert rows[str(active_request_id)]["lifecycle_state"] == "pending"
    assert rows[str(active_request_id)]["outcome"] is None
    assert rows[str(lost_request_id)]["lifecycle_state"] == "incomplete"
    assert rows[str(lost_request_id)]["outcome"] is None
    assert rows[str(lost_request_id)]["incomplete_at"] is not None
    assert rows[str(completed_request_id)]["lifecycle_state"] == "completed"
    assert rows[str(completed_request_id)]["outcome"] == RequestOutcome.SUCCEEDED.value

    database.record_request_event(make_request_event(lost_request_id))

    with database._connection() as connection:
        completed_late = connection.execute(
            "SELECT lifecycle_state, outcome, incomplete_at FROM chat_requests "
            "WHERE request_id = ?",
            (str(lost_request_id),),
        ).fetchone()
    assert tuple(completed_late) == ("completed", RequestOutcome.SUCCEEDED.value, None)


def test_user_scope_conversation_preference_and_usage_persistence(tmp_path) -> None:
    database = make_database(tmp_path)
    user_id, tenant_id, other_user_id, other_tenant_id = (
        uuid4(),
        uuid4(),
        uuid4(),
        uuid4(),
    )
    now = _STARTED_AT.isoformat()
    database.create_user(user_id, tenant_id, "one@example.test", "argon-hash", now)
    database.create_user(
        other_user_id,
        other_tenant_id,
        "two@example.test",
        "argon-hash",
        now,
    )
    conversation_id = uuid4()
    database.create_conversation(
        conversation_id,
        "Owned",
        now,
        tenant_id,
        user_id,
    )
    database.add_message(
        conversation_id,
        "user",
        "private",
        None,
        now,
        tenant_id,
        user_id,
    )
    database.set_user_preferred_model(user_id, tenant_id, "provider/model", now)

    assert database.list_conversations(tenant_id, user_id)[0].id == conversation_id
    assert database.list_conversations(other_tenant_id, other_user_id) == []
    assert database.get_conversation(
        conversation_id,
        other_tenant_id,
        other_user_id,
    ) is None
    assert database.get_user_preferred_model(user_id, tenant_id) == "provider/model"
    assert database.get_user_preferred_model(other_user_id, other_tenant_id) is None

    request_id = uuid4()
    database.record_attempt_event(
        make_attempt_event(
            request_id,
            prompt_tokens=4,
            completion_tokens=3,
            total_tokens=7,
            user_id=user_id,
            tenant_id=tenant_id,
        )
    )
    database.record_request_event(
        make_request_event(request_id, user_id=user_id, tenant_id=tenant_id)
    )
    usage = database.get_user_usage(user_id, tenant_id)
    assert len(usage) == 1
    assert tuple(usage[0]) == ("provider", "provider/model", 1, 4, 3, 7)
    assert database.get_user_usage(other_user_id, other_tenant_id) == []


def test_sqlite_writer_persists_concurrent_requests_and_attempts(tmp_path) -> None:
    from app.sqlite_instrumentation import SQLiteInstrumentationRecorder

    database = make_database(tmp_path)
    recorder = SQLiteInstrumentationRecorder(database)
    request_ids = [uuid4() for _ in range(24)]

    def submit(request_id) -> None:
        recorder.record_attempt(
            make_attempt_event(request_id, outcome=AttemptOutcome.SUCCEEDED)
        )
        recorder.record_request(make_request_event(request_id))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(submit, request_ids))

    assert recorder.flush(5.0)
    assert recorder.close(5.0)
    with database._connection() as connection:
        request_count = connection.execute(
            "SELECT COUNT(*) FROM chat_requests"
        ).fetchone()[0]
        attempt_count = connection.execute(
            "SELECT COUNT(*) FROM provider_attempts"
        ).fetchone()[0]
        orphan_count = connection.execute(
            """
            SELECT COUNT(*) FROM provider_attempts AS attempts
            LEFT JOIN chat_requests AS requests
                ON requests.request_id = attempts.request_id
            WHERE requests.request_id IS NULL
            """
        ).fetchone()[0]

    assert request_count == len(request_ids)
    assert attempt_count == len(request_ids)
    assert orphan_count == 0



def test_project_migration_and_tenant_scoped_persistence(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()

    user_one, tenant_one = uuid4(), uuid4()
    user_two, tenant_two = uuid4(), uuid4()
    database.create_user(user_one, tenant_one, "one@projects.test", "hash", now)
    database.create_user(user_two, tenant_two, "two@projects.test", "hash", now)

    project_id = uuid4()
    project = database.create_project(
        project_id,
        tenant_one,
        "Payments QA",
        "pay",
        "Regression coverage for payments.",
        user_one,
        now,
    )

    assert project["id"] == str(project_id)
    assert project["project_key"] == "PAY"
    assert project["status"] == "active"
    assert len(database.list_projects(tenant_one)) == 1
    assert database.list_projects(tenant_two) == []
    assert database.get_project(project_id, tenant_two) is None

    updated = database.update_project(
        project_id,
        tenant_one,
        name="Payments Quality",
        project_key="PAY",
        description="Updated project description.",
        now="2026-01-02T00:00:00+00:00",
    )
    assert updated is not None
    assert updated["name"] == "Payments Quality"
    assert updated["description"] == "Updated project description."

    assert database.archive_project(
        project_id,
        tenant_one,
        "2026-01-03T00:00:00+00:00",
    )
    assert database.list_projects(tenant_one) == []
    archived = database.list_projects(tenant_one, include_archived=True)
    assert len(archived) == 1
    assert archived[0]["status"] == "archived"


def test_project_key_is_unique_within_tenant_but_not_across_tenants(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user_one, tenant_one = uuid4(), uuid4()
    user_two, tenant_two = uuid4(), uuid4()
    database.create_user(user_one, tenant_one, "a@projects.test", "hash", now)
    database.create_user(user_two, tenant_two, "b@projects.test", "hash", now)

    database.create_project(
        uuid4(), tenant_one, "Project A", "CORE", "", user_one, now
    )
    database.create_project(
        uuid4(), tenant_two, "Project B", "CORE", "", user_two, now
    )

    with pytest.raises(sqlite3.IntegrityError):
        database.create_project(
            uuid4(), tenant_one, "Project C", "core", "", user_one, now
        )


def test_project_creation_requires_creator_membership(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user_id, tenant_id = uuid4(), uuid4()
    database.create_user(user_id, tenant_id, "member@projects.test", "hash", now)

    with pytest.raises(LookupError, match="not a member"):
        database.create_project(
            uuid4(),
            uuid4(),
            "Invalid Project",
            "INVALID",
            "",
            user_id,
            now,
        )


def test_requirement_persistence_and_project_scoping(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user, tenant = uuid4(), uuid4()
    other_user, other_tenant = uuid4(), uuid4()
    database.create_user(user, tenant, "req@test.test", "hash", now)
    database.create_user(other_user, other_tenant, "other-req@test.test", "hash", now)
    project = uuid4()
    database.create_project(project, tenant, "Payments", "PAY", "", user, now)

    first = database.create_requirement(
        uuid4(), project, tenant, "Payment succeeds", "Valid payment accepted.",
        "high", "manual", user, now,
    )
    second = database.create_requirement(
        uuid4(), project, tenant, "Payment declined", "Invalid payment declined.",
        "medium", "story-42", user, now,
    )
    assert first["requirement_key"] == "PAY-REQ-0001"
    assert second["requirement_key"] == "PAY-REQ-0002"
    assert len(database.list_requirements(project, tenant)) == 2
    assert database.list_requirements(project, other_tenant) == []
    assert database.get_requirement(UUID(first["id"]), project, other_tenant) is None

    updated = database.update_requirement(
        UUID(first["id"]), project, tenant,
        title="Payment processed", description="Updated detail.",
        priority="critical", status="approved", source="story-99",
        now="2026-01-02T00:00:00+00:00",
    )
    assert updated["priority"] == "critical"
    assert updated["status"] == "approved"
    assert updated["requirement_key"] == "PAY-REQ-0001"


def test_requirement_creation_rejects_archived_project(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user, tenant, project = uuid4(), uuid4(), uuid4()
    database.create_user(user, tenant, "archived-req@test.test", "hash", now)
    database.create_project(project, tenant, "Archived", "ARCH", "", user, now)
    database.archive_project(project, tenant, now)
    with pytest.raises(LookupError, match="Active project"):
        database.create_requirement(
            uuid4(), project, tenant, "Cannot create", "", "medium",
            "manual", user, now,
        )


def test_acceptance_criteria_persistence_and_scoping(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user, tenant = uuid4(), uuid4()
    other_user, other_tenant = uuid4(), uuid4()
    database.create_user(user, tenant, "criteria@test.test", "hash", now)
    database.create_user(other_user, other_tenant, "other-criteria@test.test", "hash", now)
    project = uuid4()
    database.create_project(project, tenant, "Payments", "PAY", "", user, now)
    requirement = database.create_requirement(
        uuid4(), project, tenant, "Payment processing", "",
        "high", "manual", user, now,
    )
    requirement_id = UUID(requirement["id"])

    first = database.create_acceptance_criterion(
        uuid4(), requirement_id, project, tenant,
        "A customer has a valid payment method.",
        "The customer submits a payment.",
        "The payment is accepted and a confirmation is returned.",
        "positive", user, now,
    )
    second = database.create_acceptance_criterion(
        uuid4(), requirement_id, project, tenant,
        "A customer has an expired payment method.",
        "The customer submits a payment.",
        "The payment is declined with a clear error.",
        "negative", user, now,
    )

    assert first["criterion_key"] == "PAY-REQ-0001-AC-0001"
    assert second["criterion_key"] == "PAY-REQ-0001-AC-0002"
    assert len(database.list_acceptance_criteria(requirement_id, project, tenant)) == 2
    assert database.list_acceptance_criteria(
        requirement_id, project, other_tenant
    ) == []
    assert database.get_acceptance_criterion(
        UUID(first["id"]), requirement_id, project, other_tenant
    ) is None

    updated = database.update_acceptance_criterion(
        UUID(first["id"]), requirement_id, project, tenant,
        given="A customer has a verified payment method.",
        when_action="The customer confirms the payment.",
        then_result="The payment is accepted.",
        scenario_type="boundary", status="approved",
        now="2026-01-02T00:00:00+00:00",
    )
    assert updated["scenario_type"] == "boundary"
    assert updated["status"] == "approved"
    assert updated["criterion_key"] == "PAY-REQ-0001-AC-0001"


def test_acceptance_criteria_reject_deprecated_requirement(tmp_path) -> None:
    database = make_database(tmp_path)
    now = _STARTED_AT.isoformat()
    user, tenant, project = uuid4(), uuid4(), uuid4()
    database.create_user(user, tenant, "deprecated-criteria@test.test", "hash", now)
    database.create_project(project, tenant, "Payments", "PAY", "", user, now)
    requirement = database.create_requirement(
        uuid4(), project, tenant, "Old requirement", "",
        "medium", "manual", user, now,
    )
    requirement_id = UUID(requirement["id"])
    database.update_requirement(
        requirement_id, project, tenant,
        title="Old requirement", description="", priority="medium",
        status="deprecated", source="manual", now=now,
    )
    with pytest.raises(LookupError, match="non-deprecated"):
        database.create_acceptance_criterion(
            uuid4(), requirement_id, project, tenant,
            "A condition exists.", "An action occurs.", "A result follows.",
            "positive", user, now,
        )
