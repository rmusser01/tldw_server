"""Exercise the owned fixture body without importing the application or SDK.

The fixed repository source is trusted test code, not an untrusted-code sandbox.
Only its named fixture executes; inert objects stand in for its client/user seams.
"""

import ast
import inspect
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class EmbeddingsUnitAuthFixtureTests(unittest.TestCase):
    def test_fixture_uses_active_credentials_and_keeps_owned_csrf(self):
        source = Path(__file__).parents[1] / "Embeddings" / "test_embeddings_v5_unit.py"
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        fixture = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "setup")
        fixture.decorator_list = []
        body = ast.fix_missing_locations(ast.Module(body=[fixture], type_ignores=[]))

        for credential in ("Bearer configured-first-key", "Bearer configured-second-key"):
            with self.subTest(credential=credential):
                client = Mock()
                app = SimpleNamespace(dependency_overrides={"existing": object()})
                namespace = {
                    "TestClient": lambda owned_app, client=client: client,
                    "app": app,
                    "User": SimpleNamespace,
                    "uuid": uuid,
                }
                exec(compile(body, str(source), "exec"), namespace)
                supplied = {
                    "auth_headers": {
                        "Authorization": credential,
                        "X-CSRF-Token": "unrelated-shared-fixture-token",
                    }
                }
                generator = namespace["setup"](
                    **{name: supplied[name] for name in inspect.signature(namespace["setup"]).parameters}
                )
                try:
                    data = next(generator)
                    self.assertEqual(data.auth_headers["Authorization"], credential)
                    self.assertEqual(set(data.auth_headers), {"Authorization", "X-CSRF-Token"})
                    csrf = data.auth_headers["X-CSRF-Token"]
                    self.assertTrue(csrf.startswith("test-csrf-"))
                    self.assertNotEqual(csrf, supplied["auth_headers"]["X-CSRF-Token"])
                    client.cookies.set.assert_called_once_with("csrf_token", csrf)
                    self.assertIs(data.client, client)
                    self.assertEqual((data.regular_user.id, data.regular_user.is_admin), (1, False))
                    self.assertEqual((data.admin_user.id, data.admin_user.is_admin), (2, True))
                finally:
                    generator.close()
                client.close.assert_called_once_with()
                self.assertEqual(app.dependency_overrides, {})
