"""Regression tests for expanding bind parameters and empty IN lists.

These tests pin the stability contract of the SQL compiler's expanding
parameter machinery across the three entry paths called out in the task:

* an empty list supplied to ``construct_expanded_state`` / execution,
* repeated expansion / execution with alternating list sizes,
* ``literal_binds`` compilation.

The generated SQL text and the number of bound parameters must be stable
for a given value set, and the three-valued NULL semantics of IN / NOT IN
must be preserved (empty IN matches no rows, empty NOT IN matches every
row including rows with NULL in the compared column).

The public API (``SQLCompiler.construct_expanded_state``,
``ExpandedState``, ``assert_compile``) stays compatible.
"""

import os
import tempfile
import threading
import traceback

from sqlalchemy import bindparam
from sqlalchemy import column
from sqlalchemy import create_engine
from sqlalchemy import exc
from sqlalchemy import select
from sqlalchemy import table
from sqlalchemy import text
from sqlalchemy import tuple_
from sqlalchemy.dialects import sqlite
from sqlalchemy.engine.default import DefaultDialect
from sqlalchemy.testing import eq_
from sqlalchemy.testing import expect_raises_message
from sqlalchemy.testing import fixtures
from sqlalchemy.testing import is_


def _make_table():
    return table("t", column("id"))


def _balanced_parens(sql: str) -> bool:
    depth = 0
    for ch in sql:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


class ExpandingEmptyInStabilityTest(fixtures.TestBase):
    __dialect__ = "default"

    def _compile_expanding(self, dialect=None, op="in", name="x"):
        t = _make_table()
        bp = bindparam(name, expanding=True)
        if op == "in":
            stmt = select(t.c.id).where(t.c.id.in_(bp))
        else:
            stmt = select(t.c.id).where(t.c.id.not_in(bp))
        return stmt, stmt.compile(dialect=dialect or DefaultDialect())

    def test_empty_expanded_state_sql_and_params_stable(self):
        # main path: a fresh ExpandedState for the empty list is identical
        # every time and carries no parameters.
        for dialect in (
            DefaultDialect(),
            sqlite.dialect(),
            sqlite.dialect(paramstyle="qmark"),
            sqlite.dialect(paramstyle="numeric"),
        ):
            _stmt, compiled = self._compile_expanding(dialect=dialect)
            first = compiled.construct_expanded_state({"x": []})
            second = compiled.construct_expanded_state({"x": []})

            eq_(second.statement, first.statement)
            assert "__[POSTCOMPILE" not in first.statement
            assert _balanced_parens(first.statement)

            eq_(first.parameters, {})
            eq_(first.parameter_expansion, {"x": []})
            if compiled.positional:
                eq_(first.positiontup, [])
                eq_(first.positional_parameters, ())
            else:
                is_(first.positiontup, None)

    def test_repeated_expansion_alternating_sizes_is_stable(self):
        # repeated execution-style expansion: empty -> values -> empty ...
        # the empty SQL must never drift (no uniquification counter or
        # taken-name state leaking between calls).
        _stmt, compiled = self._compile_expanding(
            dialect=sqlite.dialect(paramstyle="qmark")
        )

        empty_sqls = []
        round_sizes = []
        for values in ([], [1, 2], [], [1, 2, 3, 4], [], [9]):
            state = compiled.construct_expanded_state({"x": values})
            round_sizes.append(len(state.parameters))
            if values == []:
                empty_sqls.append(state.statement)
            else:
                eq_(len(state.parameters), len(values))
                eq_(len(state.positiontup), len(values))
                eq_(list(state.parameters.values()), values)

        eq_(round_sizes, [0, 2, 0, 4, 0, 1])
        eq_(len(set(empty_sqls)), 1)
        eq_(
            empty_sqls[0],
            "SELECT t.id \nFROM t \n"
            "WHERE t.id IN (SELECT 1 FROM (SELECT 1) WHERE 1!=1)",
        )

    def test_empty_in_and_not_in_null_semantics_through_execution(self):
        # boundary/server path: the rendered empty SQL is executed by a
        # real SQLite server and must preserve NULL semantics.
        engine = create_engine("sqlite://")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE t (id INTEGER)"))
            conn.execute(
                text("INSERT INTO t (id) VALUES (NULL), (1), (2), (3)")
            )

        t = _make_table()
        in_stmt = select(t.c.id).where(
            t.c.id.in_(bindparam("x", expanding=True))
        )
        not_in_stmt = select(t.c.id).where(
            t.c.id.not_in(bindparam("y", expanding=True))
        )

        with engine.connect() as conn:
            # empty IN never matches, not even NULL rows
            eq_(
                [r[0] for r in conn.execute(in_stmt, {"x": []})],
                [],
            )
            # non-empty still works after an empty round
            eq_(
                sorted(r[0] for r in conn.execute(in_stmt, {"x": [1, 3]})),
                [1, 3],
            )
            eq_(
                [r[0] for r in conn.execute(in_stmt, {"x": []})],
                [],
            )
            # empty NOT IN matches every row, including the NULL one
            rows = [r[0] for r in conn.execute(not_in_stmt, {"y": []})]
            eq_(set(rows), {None, 1, 2, 3})
            # non-empty NOT IN excludes the given values; a NULL column
            # value also does not match (NULL NOT IN (1) is UNKNOWN),
            # unlike the empty-list case above.
            rows = [r[0] for r in conn.execute(not_in_stmt, {"y": [1]})]
            eq_(set(rows), {2, 3})
        engine.dispose()

    def test_literal_binds_empty_and_values_stable(self):
        # literal-binds entry: values are baked into the SQL at compile
        # time; repeated compilations yield byte-identical SQL with no
        # leftover bind tokens.
        cases = [
            (
                DefaultDialect(),
                [],
                "SELECT t.id \nFROM t \nWHERE t.id IN (NULL) AND (1 != 1)",
            ),
            (
                sqlite.dialect(),
                [],
                "SELECT t.id \nFROM t \n"
                "WHERE t.id IN (SELECT 1 FROM (SELECT 1) WHERE 1!=1)",
            ),
            (
                DefaultDialect(),
                [1, 2, 3],
                "SELECT t.id \nFROM t \nWHERE t.id IN (1, 2, 3)",
            ),
        ]
        for dialect, values, expected in cases:
            t = _make_table()
            stmt = select(t.c.id).where(
                t.c.id.in_(bindparam("x", value=values, expanding=True))
            )
            sql1 = str(
                stmt.compile(
                    dialect=dialect, compile_kwargs={"literal_binds": True}
                )
            )
            sql2 = str(
                stmt.compile(
                    dialect=dialect, compile_kwargs={"literal_binds": True}
                )
            )
            eq_(sql1, sql2)
            eq_(sql1, expected)
            assert "__[POSTCOMPILE" not in sql1
            assert ":x" not in sql1

    def test_literal_binds_empty_sql_is_server_executable(self):
        # the literal-binds empty form carries no parameters and must run
        # on the server with the correct empty-set result.
        engine = create_engine("sqlite://")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE t (id INTEGER)"))
            conn.execute(text("INSERT INTO t (id) VALUES (1), (2)"))

        t = _make_table()
        for dialect in (DefaultDialect(), sqlite.dialect()):
            stmt = select(t.c.id).where(
                t.c.id.in_(bindparam("x", value=[], expanding=True))
            )
            sql = str(
                stmt.compile(
                    dialect=dialect, compile_kwargs={"literal_binds": True}
                )
            )
            with engine.connect() as conn:
                rows = conn.execute(text(sql)).all()
            eq_(rows, [])
        engine.dispose()

    def test_construct_expanded_state_escaped_name_default(self):
        # cross-entry consistency: the public default
        # escape_names=True must not raise KeyError for expanding
        # parameters whose names are escaped by the dialect.
        for name in ("[BracketsAndCase]", "has spaces", "a.b"):
            t = _make_table()
            stmt = select(t.c.id).where(
                t.c.id.in_(bindparam(name, expanding=True))
            )
            compiled = stmt.compile(dialect=sqlite.dialect())

            empty_state = compiled.construct_expanded_state({name: []})
            eq_(empty_state.parameters, {})
            assert "__[POSTCOMPILE" not in empty_state.statement
            assert _balanced_parens(empty_state.statement)

            values_state = compiled.construct_expanded_state({name: [1, 2]})
            eq_(len(values_state.parameters), 2)
            eq_(len(values_state.positiontup), 2)
            assert "__[POSTCOMPILE" not in values_state.statement

    def test_invalid_expanding_values_raise_clear_error_and_reuse(self):
        _stmt, compiled = self._compile_expanding()

        for bad in (5, 123, "not-a-list"):
            with expect_raises_message(
                exc.InvalidRequestError,
                r"Expanding bind parameter expects",
            ):
                compiled.construct_expanded_state({"x": bad})

        # an exception at the expansion boundary must not poison the
        # compiled statement; subsequent calls keep working.
        empty_state = compiled.construct_expanded_state({"x": []})
        eq_(empty_state.parameters, {})
        values_state = compiled.construct_expanded_state({"x": [7]})
        eq_(values_state.parameters, {"x_1": 7})

    def test_tuple_expanding_empty_stable(self):
        t2 = table("t2", column("a"), column("b"))
        stmt = select(t2.c.a).where(
            tuple_(t2.c.a, t2.c.b).in_(bindparam("q", expanding=True))
        )
        compiled = stmt.compile(dialect=DefaultDialect())

        s1 = compiled.construct_expanded_state({"q": []})
        s2 = compiled.construct_expanded_state({"q": []})
        eq_(s2.statement, s1.statement)
        eq_(s1.parameters, {})
        assert _balanced_parens(s1.statement)
        assert "__[POSTCOMPILE" not in s1.statement

        # non-empty tuple expansion still produces one bind per element
        s3 = compiled.construct_expanded_state({"q": [(1, "a"), (2, "b")]})
        eq_(
            sorted(s3.parameters),
            ["q_1_1", "q_1_2", "q_2_1", "q_2_2"],
        )

    def test_concurrent_repeated_execution_stable(self):
        # concurrency/cancellation-style boundary: many threads driving
        # the same statement through the engine with alternating empty
        # and non-empty lists must each observe the correct result and
        # never share expansion state.
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "expanding_stability.db")
            engine = create_engine("sqlite:///" + db_path)
            with engine.begin() as conn:
                conn.execute(text("CREATE TABLE t (id INTEGER)"))
                conn.execute(
                    text("INSERT INTO t (id) VALUES (1), (2), (3), (4)")
                )

            t = _make_table()
            stmt = select(t.c.id).where(
                t.c.id.in_(bindparam("x", expanding=True))
            )

            errors = []
            signatures = []
            lock = threading.Lock()

            def worker(worker_id):
                try:
                    with engine.connect() as conn:
                        for i in range(25):
                            values = (
                                []
                                if (i + worker_id) % 2 == 0
                                else [
                                    1,
                                    2,
                                    3,
                                ]
                            )
                            rows = [
                                r[0]
                                for r in conn.execute(
                                    stmt, {"x": values}
                                ).all()
                            ]
                            expected = () if not values else (1, 2, 3)
                            with lock:
                                signatures.append(
                                    (tuple(values), tuple(sorted(rows)))
                                )
                                assert tuple(sorted(rows)) == expected
                except Exception:  # noqa: BLE001
                    errors.append(traceback.format_exc())

            threads = [
                threading.Thread(target=worker, args=(n,)) for n in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            eq_(errors, [])
            eq_(len(signatures), 8 * 25)
            engine.dispose()

    def test_render_postcompile_empty_embedded_list(self):
        # render_postcompile finalizes the compiler in place from the
        # embedded values; an embedded empty list must yield the stable
        # empty SQL and an empty parameter set.
        t = _make_table()
        stmt = select(t.c.id).where(
            t.c.id.in_(bindparam("x", value=[], expanding=True))
        )
        compiled = stmt.compile(
            dialect=DefaultDialect(),
            compile_kwargs={"render_postcompile": True},
        )
        eq_(
            compiled.string,
            "SELECT t.id \nFROM t \nWHERE t.id IN (NULL) AND (1 != 1)",
        )
        eq_(compiled.construct_params(), {})
