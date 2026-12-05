"""Actual SQLAlchemy contracts without application imports or a PostgreSQL server.

The two fixed, checked-in sources below are trusted test inputs, not a sandbox.
Only named definitions and reviewed imports execute. The unrelated application
path-helper import is omitted; no installed application or SDK module is faked.
SQLite positives delegate the existing official memory factory and test bodies.
"""

import ast
import json
import re
import sys
import unittest
import uuid
from pathlib import Path
from types import ModuleType

from sqlalchemy import Text, bindparam, insert, select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.dialects.postgresql import psycopg
from sqlalchemy.schema import CreateTable
from sqlalchemy.sql.elements import Cast

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tldw_Server_API/app/core/Evaluations/embeddings_abtest_repository.py"
NATIVE = ROOT / "tldw_Server_API/app/core/DB_Management/Evaluations_DB.py"
OFFICIAL = ROOT / "tldw_Server_API/tests/Evaluations/test_embeddings_abtest_repository.py"
FIELDS = {
    "embedding_abtests": {"config_json", "stats_json"},
    "embedding_abtest_arms": {"stats_json", "metadata_json"},
    "embedding_abtest_queries": {"ground_truth_ids", "metadata_json"},
    "embedding_abtest_results": {
        "ranked_ids",
        "scores",
        "metrics_json",
        "ranked_distances",
        "ranked_metadatas",
        "ranked_documents",
        "rerank_scores",
    },
}


def _project_repository():
    names = {
        "_utcnow",
        "_iso_or_none",
        "_PostgresJSONText",
        "Base",
        "EmbeddingABTest",
        "EmbeddingABTestArm",
        "EmbeddingABTestQuery",
        "EmbeddingABTestResult",
        "RepositoryConfig",
        "EmbeddingABTestRepository",
    }
    imports = {
        "__future__",
        "json",
        "uuid",
        "collections.abc",
        "contextlib",
        "dataclasses",
        "datetime",
        "functools",
        "pathlib",
        "typing",
        "sqlalchemy",
        "sqlalchemy.engine",
        "sqlalchemy.orm",
        "sqlalchemy.dialects.postgresql",
        "sqlalchemy.types",
    }
    body = []
    for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = {alias.name for alias in node.names} if isinstance(node, ast.Import) else {node.module}
            if modules == {"tldw_Server_API.app.core.DB_Management.db_path_utils"}:
                continue
            if not modules <= imports:
                raise ValueError("unreviewed repository import")
            body.append(node)
        elif (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names) or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_JSON_TEXT" for target in node.targets)
        ):
            body.append(node)
    official_names = {"_make_repo", "test_create_and_fetch_abtest", "test_create_test_defaults_timestamp"}
    body.extend(
        node
        for node in ast.parse(OFFICIAL.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in official_names
    )
    module = ModuleType("_owned_abtest_json_contract")
    module.__dict__["uuid4"] = uuid.uuid4
    previous = sys.modules.get(module.__name__)
    sys.modules[module.__name__] = module
    try:
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(SOURCE), "exec"),
            module.__dict__,
        )
    except BaseException:
        if previous is None:
            sys.modules.pop(module.__name__, None)
        else:
            sys.modules[module.__name__] = previous
        raise
    return module, previous


class EmbeddingsABTestJSONTypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repository, cls.previous = _project_repository()

    @classmethod
    def tearDownClass(cls):
        if cls.previous is None:
            sys.modules.pop(cls.repository.__name__, None)
        else:
            sys.modules[cls.repository.__name__] = cls.previous

    def columns(self):
        return [
            self.repository.Base.metadata.tables[table].c[name]
            for table, fields in FIELDS.items()
            for name in sorted(fields)
        ]

    def test_inventory_matches_existing_native_jsonb_fields(self):
        tree = ast.parse(NATIVE.read_text(encoding="utf-8"))
        database = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EvaluationsDatabase"
        )
        initialize = next(
            node
            for node in database.body
            if isinstance(node, ast.FunctionDef) and node.name == "_initialize_database_postgres"
        )
        assignment = next(
            node
            for node in initialize.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ddl" for target in node.targets)
        )
        ddl = ast.literal_eval(assignment.value)
        native = {
            table: set(re.findall(r"^\s*([a-z_]+)\s+JSONB\b", definition, re.MULTILINE))
            for table, definition in re.findall(
                r"CREATE TABLE IF NOT EXISTS (embedding_abtest\w*)\s*\((.*?)\n\s*\);", ddl, re.DOTALL
            )
        }
        self.assertEqual(native, FIELDS)
        self.assertEqual(len(self.columns()), 13)

    def test_postgres_binds_are_jsonb_expressions(self):
        for dialect in (postgresql.dialect(), psycopg.dialect()):
            for column in self.columns():
                with self.subTest(driver=dialect.driver, column=str(column)):
                    bound = bindparam("document", '{"nested":["雪",null]}', type_=column.type)
                    expression = column.type.dialect_impl(dialect).bind_expression(bound)
                    self.assertIsInstance(expression, Cast)
                    self.assertIsInstance(expression.type, postgresql.JSONB)
                    self.assertIs(expression.clause, bound)

    def test_postgres_projects_native_jsonb_and_historical_text_as_text(self):
        for dialect in (postgresql.dialect(), psycopg.dialect()):
            for column in self.columns():
                with self.subTest(driver=dialect.driver, column=str(column)):
                    expression = column.type.dialect_impl(dialect).column_expression(column)
                    self.assertIsInstance(expression, Cast)
                    self.assertIsInstance(expression.type, Text)
                    self.assertIs(expression.clause, column)

    def test_actual_postgres_insert_and_select_compile_both_casts(self):
        for dialect in (postgresql.dialect(), psycopg.dialect()):
            for column in self.columns():
                with self.subTest(driver=dialect.driver, column=str(column)):
                    values = {key.name: "owned-key" for key in column.table.primary_key}
                    values[column.key] = '{"actual":[1,true]}'
                    write = insert(column.table).values(values)
                    compiled = write.compile(dialect=dialect)
                    self.assertIn("AS JSONB)", str(compiled))
                    self.assertEqual(compiled.params[column.key], '{"actual":[1,true]}')
                    read = str(select(column).compile(dialect=dialect))
                    self.assertIn(f"CAST({column} AS TEXT)", read)

    def test_sqlite_compilation_and_all_existing_text_ddl_stay_unchanged(self):
        dialect = sqlite.dialect()
        for column in self.columns():
            with self.subTest(column=str(column)):
                values = {key.name: "owned-key" for key in column.table.primary_key}
                values[column.key] = "null"
                sql = str(insert(column.table).values(values).compile(dialect=dialect))
                self.assertNotIn("CAST(", sql)
                self.assertNotIn("CAST(", str(select(column).compile(dialect=dialect)))
                for target in (dialect, postgresql.dialect(), psycopg.dialect()):
                    self.assertEqual(column.type.compile(dialect=target), "TEXT")
                    self.assertNotIn("JSONB", str(CreateTable(column.table).compile(dialect=target)))

    def test_sqlite_has_no_bind_or_result_adaptation(self):
        dialect = sqlite.dialect()
        for column in self.columns():
            with self.subTest(column=str(column)):
                implementation = column.type.dialect_impl(dialect)
                bound = bindparam("document", "null", type_=column.type)
                self.assertIsNone(implementation.bind_expression(bound))
                self.assertIsNone(implementation.column_expression(column))

    def test_bind_and_projected_result_preserve_json_strings_and_sql_null(self):
        documents = [
            None,
            "null",
            '"null"',
            '"雪☃"',
            "true",
            "false",
            "0",
            "-1",
            "1.25",
            "[]",
            "{}",
            '[1,"雪",null,{"nested":false}]',
            '{ "b": [1, 2], "a": "雪" }',
        ]
        for dialect in (postgresql.dialect(), psycopg.dialect(), sqlite.dialect()):
            for column in self.columns():
                implementation = column.type.dialect_impl(dialect)
                bind = implementation.bind_processor(dialect)
                projected = implementation.column_expression(column)
                result_type = projected.type if projected is not None else implementation
                result = result_type.result_processor(dialect, None)
                for document in documents:
                    with self.subTest(dialect=dialect.name, column=str(column), document=document):
                        actual_bind = bind(document) if bind is not None else document
                        actual_result = result(document) if result is not None else document
                        self.assertEqual(actual_bind, document)
                        self.assertEqual(actual_result, document)
                        if document is not None:
                            self.assertEqual(json.loads(actual_bind), json.loads(document))

    def test_projection_is_only_on_the_outgoing_select_boundary(self):
        column = self.repository.EmbeddingABTest.__table__.c.config_json
        nested = select(column).subquery()
        statement = select(nested.c.config_json)
        for dialect in (postgresql.dialect(), psycopg.dialect()):
            with self.subTest(driver=dialect.driver):
                sql = str(statement.compile(dialect=dialect))
                self.assertEqual(sql.count("CAST("), 1)
                self.assertIn("AS TEXT)", sql)

    def run_official_sqlite(self, name):
        factory = self.repository._make_repo
        owned = []

        def capture_factory():
            repository = factory()
            owned.append(repository)
            return repository

        self.repository._make_repo = capture_factory
        try:
            getattr(self.repository, name)()
        finally:
            self.repository._make_repo = factory
            for repository in owned:
                repository._engine.dispose()

    def test_existing_official_sqlite_crud_body(self):
        self.run_official_sqlite("test_create_and_fetch_abtest")

    def test_existing_official_sqlite_timestamp_body(self):
        self.run_official_sqlite("test_create_test_defaults_timestamp")
