"""Regression tests for nested (SAVEPOINT) transaction exception recovery.

Pins the consistency contract required after
:meth:`_orm.Session.begin_nested` + a failing :meth:`_orm.Session.flush`
followed by SAVEPOINT rollback:

* the identity map is reconciled (savepoint-local new objects are returned to
  transient and removed from the identity map; pre-existing persistent
  objects keep their identity keys; deleted objects are restored);
* expiration / modification state is reconciled (objects dirtied inside the
  savepoint are expired so their next access reflects the rolled-back
  database state);
* the outer transaction keeps its commit semantics: committing it persists
  only changes that belong to the outer scope, never changes discarded by
  the savepoint rollback.

Each test builds its own isolated SQLite engine and an imperatively mapped
model so the module is self-contained and does not interact with the shared
mapper registry used by the rest of the ORM suite.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import MetaData
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import create_engine
from sqlalchemy import event
from sqlalchemy import select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session
from sqlalchemy.orm import registry

from sqlalchemy.testing import fixtures


def _build_env(db_path: str | None = None) -> tuple[Any, Any, Any]:
    metadata = MetaData()
    users_table = Table(
        "nsr_users",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("name", String(50), unique=True, nullable=False),
    )
    mapper_registry = registry(metadata=metadata)

    class User:
        def __init__(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                setattr(self, key, value)

    mapper_registry.map_imperatively(User, users_table)

    url = (
        f"sqlite:///{db_path}" if db_path is not None else "sqlite:///:memory:"
    )
    engine = create_engine(url)
    metadata.create_all(engine)
    with Session(engine) as seed:
        seed.add_all(
            [
                User(name="alice"),
                User(name="bob"),
                User(name="carol"),
            ]
        )
        seed.commit()

    return engine, User, mapper_registry


def _names(engine: Any, User: Any) -> list[str]:
    with Session(engine) as s:
        return [r for (r,) in s.execute(select(User.name).order_by(User.id))]


class NestedSavepointRecoveryTest(fixtures.TestBase):
    def setup_method(self) -> None:
        self.engine, self.User, self.mapper_registry = _build_env()

    def teardown_method(self) -> None:
        self.engine.dispose()
        self.mapper_registry.dispose()

    def _duplicate_carol(self):
        return self.User(name="carol")

    # -- main path -------------------------------------------------------

    def test_manual_nested_rollback_restores_identity_and_outer_commit(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            alice = session.scalar(select(User).where(User.name == "alice"))

            nested = session.begin_nested()
            alice.name = "alice-in-savepoint"
            inserted = User(name="savepoint-only")
            failing = self._duplicate_carol()
            session.add_all([inserted, failing])

            with pytest.raises(Exception):
                session.flush()

            nested.rollback()

            # Identity map reconciliation
            assert sa_inspect(inserted).transient
            assert sa_inspect(inserted).session is None
            assert sa_inspect(failing).transient
            assert failing not in session.new
            assert sa_inspect(alice).persistent
            assert sa_inspect(alice).key == (User, (1,), None)

            # Expiration reconciliation
            assert sa_inspect(alice).expired
            assert alice.name == "alice"

            # Transaction stack is back on the outer transaction
            assert session.get_nested_transaction() is None
            outer = session.get_transaction()
            assert outer is not None and outer.nested is False

            # Outer commit semantics
            session.add(User(name="outer-only"))
            session.commit()

            assert _names(engine, User) == [
                "alice",
                "bob",
                "carol",
                "outer-only",
            ]
        finally:
            session.close()

    def test_context_manager_propagation_recovers_and_outer_commit(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            alice = session.scalar(select(User).where(User.name == "alice"))

            with pytest.raises(Exception):
                with session.begin_nested():
                    alice.name = "alice-in-savepoint"
                    session.add(User(name="savepoint-only"))
                    session.add(self._duplicate_carol())
                    session.flush()

            assert session.get_nested_transaction() is None
            outer = session.get_transaction()
            assert outer is not None and outer.is_active
            assert alice.name == "alice"

            session.add(User(name="outer-after-cm"))
            session.commit()

            assert _names(engine, User) == [
                "alice",
                "bob",
                "carol",
                "outer-after-cm",
            ]
        finally:
            session.close()

    def test_successful_flush_inside_savepoint_then_later_failure(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            nested = session.begin_nested()

            earlier = User(name="savepoint-earlier")
            session.add(earlier)
            session.flush()
            assert sa_inspect(earlier).persistent
            assert sa_inspect(earlier).key is not None

            session.add(self._duplicate_carol())
            with pytest.raises(Exception):
                session.flush()

            nested.rollback()

            assert sa_inspect(earlier).transient
            assert sa_inspect(earlier).session is None
            assert sa_inspect(earlier).key is None
            assert earlier not in session.identity_map.values()

            session.add(User(name="outer-after-partial"))
            session.commit()

            names = _names(engine, User)
            assert "savepoint-earlier" not in names
            assert names == ["alice", "bob", "carol", "outer-after-partial"]
        finally:
            session.close()

    def test_deep_nesting_only_innermost_savepoint_is_discarded(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            outer_sp = session.begin_nested()
            sp1_user = User(name="sp1-user")
            session.add(sp1_user)
            session.flush()

            inner_sp = session.begin_nested()
            sp2_user = User(name="sp2-user")
            session.add(sp2_user)
            session.add(self._duplicate_carol())
            with pytest.raises(Exception):
                session.flush()

            inner_sp.rollback()

            assert sa_inspect(sp2_user).transient
            assert sa_inspect(sp1_user).persistent
            assert session._transaction is outer_sp

            outer_sp.commit()

            session.add(User(name="outer-final"))
            session.commit()

            names = _names(engine, User)
            assert "sp2-user" not in names
            assert "sp1-user" in names
            assert names[-1] == "outer-final"
        finally:
            session.close()

    def test_deleted_persistent_object_restored_after_failed_flush(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            bob = session.scalar(select(User).where(User.name == "bob"))

            nested = session.begin_nested()
            session.delete(bob)
            session.add(self._duplicate_carol())
            with pytest.raises(Exception):
                session.flush()

            nested.rollback()

            assert sa_inspect(bob).persistent
            assert bob in session
            assert bob.name == "bob"

            session.add(User(name="outer-after-delete-restore"))
            session.commit()

            assert _names(engine, User) == [
                "alice",
                "bob",
                "carol",
                "outer-after-delete-restore",
            ]
        finally:
            session.close()

    # -- boundary paths ---------------------------------------------------

    def test_session_rollback_after_nested_failure_discards_everything(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            alice = session.scalar(select(User).where(User.name == "alice"))

            nested = session.begin_nested()
            alice.name = "alice-changed"
            session.add(User(name="savepoint-user"))
            session.add(self._duplicate_carol())
            with pytest.raises(Exception):
                session.flush()

            session.rollback()

            assert session.get_transaction() is None
            assert alice.name == "alice"
            assert _names(engine, User) == ["alice", "bob", "carol"]

            session.add(User(name="after-full-rollback"))
            session.commit()
            assert _names(engine, User) == [
                "alice",
                "bob",
                "carol",
                "after-full-rollback",
            ]
        finally:
            session.close()

    def test_baseexception_at_flush_boundary_escalates_chain_rollback(
        self, tmp_path
    ):
        # A file-backed database is used because the cancellation-style
        # BaseException invalidates the checked-out connection; an in-memory
        # database would be discarded together with that connection.
        engine, User, mapper_registry = _build_env(
            db_path=str(tmp_path / "cancel_recovery.db")
        )
        try:

            @event.listens_for(engine, "before_cursor_execute")
            def _interrupt(
                conn, cursor, statement, parameters, context, executemany
            ):
                if statement.startswith("INSERT INTO nsr_users") and (
                    "cancelled-user" in str(parameters)
                ):
                    raise KeyboardInterrupt("simulated cancellation")

            session = Session(engine)
            try:
                session.begin()
                nested = session.begin_nested()
                session.add(User(name="cancelled-user"))

                with pytest.raises(KeyboardInterrupt):
                    session.flush()

                # The cancellation invalidated the connection; the flush
                # recovery escalates to a full chain rollback so the Session
                # is left in the canonical rolled-back state without an extra
                # Session.rollback() call.
                assert session.get_transaction() is None
                assert nested._state.name == "CLOSED"

                session.add(User(name="after-cancellation"))
                session.commit()

                names = _names(engine, User)
                assert "cancelled-user" not in names
                assert "after-cancellation" in names
            finally:
                session.close()
        finally:
            engine.dispose()
            mapper_registry.dispose()

    def test_clean_outer_commit_after_recovery_is_noop_safe(self):
        engine, User = self.engine, self.User
        session = Session(engine)
        try:
            session.begin()
            nested = session.begin_nested()
            session.add(User(name="ghost"))
            session.add(self._duplicate_carol())
            with pytest.raises(Exception):
                session.flush()
            nested.rollback()
            session.commit()
        finally:
            session.close()

        assert _names(engine, User) == ["alice", "bob", "carol"]
