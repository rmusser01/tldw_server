"""DB-free characterization of the shared policy and frozen command boundary."""

import ast
import inspect
from dataclasses import dataclass, replace
from types import MappingProxyType

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.UserProfiles.pipeline import update_policy as policy
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileUpdateCommand


@pytest.fixture(autouse=True)
def _isolate_user_profile_authnz_db():
    """Override the parent DB fixture: pure policy properties never open a DB."""


@dataclass(frozen=True)
class Entry:
    key: str = "preferences.test"
    type: str = "string"
    editable_by: tuple = ("user",)
    enum: tuple | None = None
    minimum: float | None = None
    maximum: float | None = None


@pytest.mark.parametrize(
    "kind,value,expected",
    [
        ("string", "x", (True, "x", None)),
        ("string", 1, (False, None, "type_mismatch")),
        ("integer", True, (False, None, "type_mismatch")),
        ("integer", 1.0, (False, None, "type_mismatch")),
        ("integer", 0, (True, 0, None)),
        ("integer", 10, (True, 10, None)),
        ("integer", -1, (False, None, "min_violation")),
        ("integer", 11, (False, None, "max_violation")),
        ("number", False, (False, None, "type_mismatch")),
        ("number", "1", (False, None, "type_mismatch")),
        ("number", 0, (True, 0.0, None)),
        ("number", 10, (True, 10.0, None)),
        ("number", 1.5, (True, 1.5, None)),
        ("number", -0.1, (False, None, "min_violation")),
        ("number", 10.1, (False, None, "max_violation")),
        ("boolean", True, (True, True, None)),
        ("boolean", 1, (False, None, "type_mismatch")),
        ("json", {}, (True, {}, None)),
        ("json", [], (True, [], None)),
        ("json", (), (False, None, "type_mismatch")),
        ("json", "{}", (False, None, "type_mismatch")),
        ("other", 1, (False, None, "unsupported_type")),
    ],
)
def test_catalog_types_and_boundaries(kind, value, expected):
    assert policy.validate_value(Entry(type=kind, minimum=0, maximum=10), value) == expected


def test_enum_precedes_type_and_boundaries():
    entry = Entry(type="integer", enum=(1,), minimum=2)
    assert policy.validate_value(entry, "1") == (False, None, "enum_violation")
    assert policy.validate_value(entry, 1) == (False, None, "min_violation")


def test_admin_implications_do_not_grant_user_or_bypass_editability():
    roles = policy.normalize_roles({" ADMIN ", "", None})
    assert roles == {"admin", "org_admin", "team_admin", "platform_admin"}
    assert not policy.can_edit(Entry(), roles)
    assert policy.can_edit(Entry(editable_by=("platform_admin",)), roles)
    assert not policy.can_edit(Entry(editable_by=("platform_admin",)), {"org_admin"})
    assert not policy.can_edit(Entry(editable_by=("USER",)), {"user"})


@pytest.mark.parametrize("key", ["preferences.test", "limits.test", "identity.email", "memberships.teams.role"])
def test_null_override_deletion_and_rejection_precedence(key):
    entry = Entry(key=key)
    assert policy.validate_update(None, None, {"user"}) == (False, None, "unknown_key")
    assert policy.validate_update(entry, None, set()) == (False, None, "forbidden")
    expected = (True, None, None) if key.startswith(("preferences.", "limits.")) else (False, None, "null_not_allowed")
    assert policy.validate_update(entry, None, {"user"}) == expected


@pytest.mark.parametrize("value", ["User.Name@Example.COM", " User.Name@example.com "])
def test_email_normalization(value):
    assert policy.normalize_email(value) == "user.name@example.com"


def test_email_rejection_has_stable_private_diagnostic():
    with pytest.raises(ValueError, match="^invalid_email$"):
        policy.normalize_email("private-invalid-email")


@pytest.mark.parametrize("key,scope", [("memberships.orgs.role", "org"), ("memberships.teams.role", "team")])
@pytest.mark.parametrize(
    "value,expected",
    [
        (7, (False, None, "invalid_value")),
        ({}, (False, None, "invalid_membership_payload")),
        ({"role": None}, (False, None, "invalid_value")),
        ({"role": "superadmin"}, (False, None, "enum_violation")),
        (" ADMIN ", (True, "admin", None)),
    ],
)
def test_scoped_role_validation(key, scope, value, expected):
    assert policy.validate_value(Entry(key=key, enum=("admin", "member")), value) == expected


@pytest.mark.parametrize("scope", ["org", "team"])
@pytest.mark.parametrize("raw_id,expected", [(True, 1), ("7", 7), (7.9, 7), (0, 0), (-1, -1)])
def test_scope_ids_preserve_existing_int_coercion(scope, raw_id, expected):
    assert policy.parse_scoped_role_payload({f"{scope}_id": raw_id, "role": "admin"}, scope=scope) == (
        expected,
        "admin",
    )
    assert policy.parse_scoped_role_payload("member", scope=scope) == (None, "member")


@pytest.mark.parametrize("scope", ["org", "team"])
def test_scope_payload_diagnostics_precede_resolution(scope):
    with pytest.raises(ValueError, match="^invalid_membership_payload$"):
        policy.parse_scoped_role_payload({"role": "member"}, scope=scope)
    with pytest.raises(ValueError, match=f"^invalid_{scope}_id$"):
        policy.parse_scoped_role_payload({f"{scope}_id": None, "role": "member"}, scope=scope)


@pytest.mark.parametrize(
    "value,message",
    [
        ([], "invalid_team_membership"),
        ({}, "invalid_team_id"),
        ({"team_id": "bad", "action": "bad"}, "invalid_team_id"),
        ({"team_id": 1}, "invalid_team_action"),
    ],
)
def test_team_payload_diagnostics(value, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        policy.parse_team_membership_payload(value)


def test_team_payload_keeps_writer_role_validation_boundary():
    assert policy.parse_team_membership_payload({"team_id": "7", "action": " ADD ", "role": 7}) == (7, "add", "7")
    assert policy.parse_team_membership_payload({"team_id": True, "action": "remove"}) == (1, "remove", None)


def test_frozen_command_payloads_are_explicitly_supported_without_changing_legacy_boundary():
    command = ProfileUpdateCommand(
        actor_user_id=1,
        target_user_id=2,
        updates=(
            ("memberships.teams.role", {"team_id": "7", "role": " LEAD "}),
            ("preferences.test", [{"nested": [1]}]),
            ("memberships.teams.member", {"team_id": 7, "action": "add"}),
        ),
    )
    role_value = command.updates[0][1]
    entry = Entry(key="memberships.teams.role")
    ok, normalized, reason = policy.validate_value(entry, role_value, frozen=True)
    assert (ok, dict(normalized), reason) == (True, {"team_id": "7", "role": "lead"}, None)
    assert isinstance(normalized, MappingProxyType)
    assert role_value["role"] == " LEAD "
    assert policy.parse_scoped_role_payload(normalized, scope="team", frozen=True) == (7, "lead")
    json_entry = replace(entry, key="preferences.test", type="json")
    assert policy.validate_value(json_entry, command.updates[1][1], frozen=True) == (True, command.updates[1][1], None)
    assert policy.validate_value(json_entry, command.updates[1][1]) == (False, None, "type_mismatch")
    assert policy.parse_team_membership_payload(command.updates[2][1], frozen=True) == (7, "add", None)


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["preferences.test", "unknown", "limits.test"]),
            st.one_of(st.none(), st.integers(), st.text()),
        ),
        max_size=25,
    )
)
def test_policy_preserves_order_duplicates_and_determinism(updates):
    catalog = {key: Entry(key=key) for key in ("preferences.test", "limits.test")}

    def evaluate(pairs):
        return [
            (index, key, policy.validate_update(catalog.get(key), value, {"user"}))
            for index, (key, value) in enumerate(pairs)
        ]

    decisions = evaluate(updates)
    assert [(index, key) for index, key, _ in decisions] == list(enumerate(key for key, _ in updates))
    assert decisions == evaluate(iter(updates))


@given(st.integers(min_value=-1000, max_value=1000))
def test_numeric_limit_invariant(value):
    result = policy.validate_update(Entry(key="limits.test", type="integer", minimum=0, maximum=100), value, {"user"})
    assert result == (
        (True, value, None) if 0 <= value <= 100 else (False, None, "min_violation" if value < 0 else "max_violation")
    )


JSON_VALUES = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.text()),
    lambda children: st.one_of(st.lists(children, max_size=4), st.dictionaries(st.text(), children, max_size=4)),
    max_leaves=15,
)


@given(st.one_of(st.lists(JSON_VALUES, max_size=4), st.dictionaries(st.text(), JSON_VALUES, max_size=4)))
def test_frozen_json_validation_preserves_raw_catalog_decision(value):
    from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import freeze_value

    frozen = freeze_value(value)
    entry = Entry(type="json", enum=(value,))
    assert policy.validate_value(entry, value) == (True, value, None)
    assert policy.validate_value(entry, frozen, frozen=True) == (True, frozen, None)


@given(st.sampled_from(["org", "team"]), st.integers(), st.sampled_from([" OWNER ", "ADMIN", " lead", "member"]))
def test_frozen_membership_parsing_matches_recorded_normalization(scope, scope_id, role):
    command = ProfileUpdateCommand(
        actor_user_id=1,
        target_user_id=2,
        updates=((f"memberships.{scope}s.role", {f"{scope}_id": str(scope_id), "role": role}),),
    )
    key, value = command.updates[0]
    ok, normalized, reason = policy.validate_value(Entry(key=key), value, frozen=True)
    assert (ok, reason) == (True, None)
    assert policy.parse_scoped_role_payload(normalized, scope=scope, frozen=True) == (scope_id, role.strip().lower())


def test_pure_policy_import_boundary():
    tree = ast.parse(inspect.getsource(policy))
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imports == {"__future__", "collections.abc", "types", "typing", "pydantic", "contracts"}
    assert not any(isinstance(node, ast.Import) for node in ast.walk(tree))
