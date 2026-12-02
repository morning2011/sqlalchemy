"""Tests for the ORM optimistic-lock / bulk UPDATE rowcount contract.

Covers the combination called out in the task specification: a mapper
configured with ``version_id_col``, a *bulk* UPDATE (both
``Session.bulk_update_mappings`` and the ORM bulk parameter-list form
of ``session.execute(update(Model), params)``), database triggers that
distort the reported row count, and ``RETURNING`` in the emitted
statement.

The conflict-detection basis must be explicit: when ``RETURNING`` rows
are available they are the exact count of rows that matched the
``primary key + version_id`` predicate, independent of DBAPI
``cursor.rowcount`` timing or trigger-induced writes.  A version
conflict must therefore always surface as :class:`StaleDataError`
(no false success), while a correct bulk update must not be rejected
(no false conflict) when the rowcount signal is distorted.

These tests run on SQLite, which supports both triggers and
``UPDATE ... RETURNING`` and whose pysqlite driver reports an
unusable rowcount for a RETURNING statement until the rows are
fetched (``Dialect.supports_sane_rowcount_returning is False``).
"""

from __future__ import annotations

import pytest

from sqlalchemy import Column
from sqlalchemy import create_engine
from sqlalchemy import Integer
from sqlalchemy import MetaData
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import text
from sqlalchemy import update
from sqlalchemy.engine.cursor import CursorResult
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session
from sqlalchemy.orm import registry
from sqlalchemy.orm.exc import StaleDataError
from sqlalchemy.testing import eq_
from sqlalchemy.testing import fixtures
from sqlalchemy.testing import mock

# A trigger that performs an additional write on the triggering row.
# It does not change the number of rows returned by the outer UPDATE's
# RETURNING clause, but it is the "trigger modifies row count"
# server-side behaviour that can make a raw driver rowcount ambiguous
# on some backends/drivers.
TRIGGER_REUPDATE = """
CREATE TRIGGER trg_version_bulk_reupdate AFTER UPDATE ON version_table
BEGIN
    UPDATE version_table
       SET value = NEW.value || '-triggered'
     WHERE id = NEW.id;
END
"""


# A trigger that aborts the statement, exercising the exception
# boundary: the database error must propagate unchanged rather than be
# reinterpreted as a version conflict.
TRIGGER_ABORT = """
CREATE TRIGGER trg_version_bulk_abort BEFORE UPDATE ON version_table
BEGIN
    SELECT RAISE(ABORT, 'version bulk trigger abort');
END
"""


@pytest.fixture
def version_bulk_db():
    engine = create_engine("sqlite:///:memory:")
    metadata = MetaData()
    version_table = Table(
        "version_table",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("version_id", Integer, nullable=False),
        Column("value", String(40), nullable=False),
        Column("scope", Integer, nullable=False, server_default=text("1")),
    )
    metadata.create_all(engine)

    mapper_registry = registry()

    class VersionedRow:
        pass

    mapper_registry.map_imperatively(
        VersionedRow,
        version_table,
        version_id_col=version_table.c.version_id,
    )

    with engine.begin() as conn:
        conn.execute(
            version_table.insert().values(
                id=1, version_id=1, value="row1", scope=1
            )
        )
        conn.execute(
            version_table.insert().values(
                id=2, version_id=1, value="row2", scope=1
            )
        )

    yield engine, VersionedRow, version_table

    engine.dispose()


def _install_trigger(engine, sql):
    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS trg_version_bulk_reupdate"))
        conn.execute(text("DROP TRIGGER IF EXISTS trg_version_bulk_abort"))
        conn.execute(text(sql))


def _rows(engine, version_table):
    with engine.connect() as conn:
        return conn.execute(
            version_table.select().order_by(version_table.c.id)
        ).all()


def _snapshot(engine, version_table):
    return [
        (row.id, row.version_id, row.value)
        for row in _rows(engine, version_table)
    ]


class TestBulkUpdateMappingsVersionContract(fixtures.TestBase):
    """The legacy/canonical ``Session.bulk_update_mappings`` entry."""

    def test_happy_path_with_reupdate_trigger(self, version_bulk_db):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            session.bulk_update_mappings(
                VersionedRow,
                [
                    {"id": 1, "value": "one", "version_id": 1},
                    {"id": 2, "value": "two", "version_id": 1},
                ],
            )
            session.commit()

        eq_(
            _snapshot(engine, version_table),
            [
                (1, 2, "one-triggered"),
                (2, 2, "two-triggered"),
            ],
        )

    def test_stale_version_raises_and_rolls_back(self, version_bulk_db):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            with pytest.raises(StaleDataError) as exc_info:
                session.bulk_update_mappings(
                    VersionedRow,
                    [
                        # row 1 was concurrently advanced to version 2
                        {"id": 1, "value": "one", "version_id": 2},
                        {"id": 2, "value": "two", "version_id": 1},
                    ],
                )
            assert "expected to update 2 row(s); 1 were matched." in str(
                exc_info.value
            )
            session.rollback()

        # the losing row and the winning row are both rolled back
        eq_(
            _snapshot(engine, version_table),
            [(1, 1, "row1"), (2, 1, "row2")],
        )

    def test_trigger_abort_is_dbapi_error_not_stale_error(
        self, version_bulk_db
    ):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_ABORT)

        with Session(engine) as session:
            with pytest.raises(DBAPIError, match="version bulk trigger abort"):
                session.bulk_update_mappings(
                    VersionedRow,
                    [{"id": 1, "value": "one", "version_id": 1}],
                )
            session.rollback()

        eq_(
            _snapshot(engine, version_table),
            [(1, 1, "row1"), (2, 1, "row2")],
        )

    def test_flush_path_still_verifies_with_trigger(self, version_bulk_db):
        """The unit-of-work flush chain shares the rowcount contract."""
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            row1 = session.get(VersionedRow, 1)
            row1.value = "flushed-one"
            session.commit()

        eq_(
            _snapshot(engine, version_table),
            [(1, 2, "flushed-one-triggered"), (2, 1, "row2")],
        )


class TestOrmBulkUpdateReturningVersionContract(fixtures.TestBase):
    """Modern ``session.execute(update(Model).returning(...), params)``
    with a parameter list, which routes through ``_bulk_update``."""

    def test_happy_path_returning_and_trigger_no_false_conflict(
        self, version_bulk_db
    ):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            # On SQLite the explicit RETURNING result makes the raw
            # cursor.rowcount read as 0 before rows are fetched; the
            # contract must use the returned-row basis and succeed.
            result = session.execute(
                update(VersionedRow).returning(VersionedRow.id),
                [
                    {"id": 1, "value": "one", "version_id": 1},
                    {"id": 2, "value": "two", "version_id": 1},
                ],
                execution_options={"synchronize_session": None},
            )
            # the bulk parameter-list chain does not deliver the
            # per-row RETURNING stream to the caller; it is consumed
            # internally as the conflict-detection basis.
            eq_(result.all(), [])
            session.commit()

        eq_(
            _snapshot(engine, version_table),
            [
                (1, 2, "one-triggered"),
                (2, 2, "two-triggered"),
            ],
        )

    def test_stale_version_with_returning_still_detected(
        self, version_bulk_db
    ):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            with pytest.raises(StaleDataError) as exc_info:
                session.execute(
                    update(VersionedRow).returning(VersionedRow.id),
                    [
                        {"id": 1, "value": "one", "version_id": 2},
                        {"id": 2, "value": "two", "version_id": 1},
                    ],
                    execution_options={"synchronize_session": None},
                )
            assert "expected to update 2 row(s); 1 were matched." in str(
                exc_info.value
            )
            session.rollback()

        eq_(
            _snapshot(engine, version_table),
            [(1, 1, "row1"), (2, 1, "row2")],
        )

    def test_contaminated_rowcount_does_not_cause_false_success(
        self, version_bulk_db
    ):
        """Simulate a trigger/driver that reports a fabricated rowcount.

        A naive ``sum(cursor.rowcount) == len(records)`` basis would
        see the fabricated ``1`` for the stale record and report
        success.  The RETURNING-row basis reports the true zero matches
        for the stale version and raises StaleDataError.
        """
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        @property
        def fabricated_rowcount(self):
            # trigger-induced / broken driver count: always claims one
            # matched row per statement
            return 1

        with Session(engine) as session:
            with mock.patch.object(
                CursorResult, "rowcount", new=fabricated_rowcount
            ):
                with pytest.raises(StaleDataError) as exc_info:
                    session.execute(
                        update(VersionedRow).returning(VersionedRow.id),
                        [
                            {"id": 1, "value": "one", "version_id": 2},
                            {"id": 2, "value": "two", "version_id": 1},
                        ],
                        execution_options={"synchronize_session": None},
                    )
            assert "expected to update 2 row(s); 1 were matched." in str(
                exc_info.value
            )
            session.rollback()

        eq_(
            _snapshot(engine, version_table),
            [(1, 1, "row1"), (2, 1, "row2")],
        )

    def test_contaminated_rowcount_happy_path_still_succeeds(
        self, version_bulk_db
    ):
        """Inflated rowcount (e.g. trigger counted extra writes) must
        not turn a correct RETURNING-backed bulk update into a false
        StaleDataError."""
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        @property
        def inflated_rowcount(self):
            return 99

        with Session(engine) as session:
            with mock.patch.object(
                CursorResult, "rowcount", new=inflated_rowcount
            ):
                session.execute(
                    update(VersionedRow).returning(VersionedRow.id),
                    [
                        {"id": 1, "value": "one", "version_id": 1},
                        {"id": 2, "value": "two", "version_id": 1},
                    ],
                    execution_options={"synchronize_session": None},
                )
            session.commit()

        eq_(
            _snapshot(engine, version_table),
            [
                (1, 2, "one-triggered"),
                (2, 2, "two-triggered"),
            ],
        )

    def test_extra_where_criteria_keep_version_contract(self, version_bulk_db):
        """Additional user WHERE criteria are ANDed into the per-row
        version-guarded statement; a stale version must still conflict
        instead of being silently skipped (false success)."""
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            with pytest.raises(StaleDataError):
                session.execute(
                    update(VersionedRow).where(VersionedRow.scope == 1),
                    [
                        {"id": 1, "value": "one", "version_id": 2},
                        {"id": 2, "value": "two", "version_id": 1},
                    ],
                    execution_options={"synchronize_session": None},
                )
            session.rollback()

        eq_(
            _snapshot(engine, version_table),
            [(1, 1, "row1"), (2, 1, "row2")],
        )

    def test_extra_where_criteria_matching_all_succeeds(self, version_bulk_db):
        engine, VersionedRow, version_table = version_bulk_db
        _install_trigger(engine, TRIGGER_REUPDATE)

        with Session(engine) as session:
            session.execute(
                update(VersionedRow).where(VersionedRow.scope == 1),
                [
                    {"id": 1, "value": "one", "version_id": 1},
                    {"id": 2, "value": "two", "version_id": 1},
                ],
                execution_options={"synchronize_session": None},
            )
            session.commit()

        eq_(
            _snapshot(engine, version_table),
            [
                (1, 2, "one-triggered"),
                (2, 2, "two-triggered"),
            ],
        )
