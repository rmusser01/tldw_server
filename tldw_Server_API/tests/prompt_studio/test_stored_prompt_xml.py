"""Check XML standardization through the exported improver and stored version."""

import pytest
from defusedxml.ElementTree import fromstring

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import DatabaseError
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import PromptImprover
from tldw_Server_API.tests.prompt_studio.test_structured_prompt_versions import _make_prompt_definition_payload

pytestmark = pytest.mark.integration


def test_standardize_persists_xml_in_the_original_fields(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("XML test", user_id="owner")
    system = 'Use <tools> & keep "rules" intact.\r\nRésumé 😀'
    user = "Opening & context\nPart One:\nRead <a> & <b>\nThen continue.\nEmpty:\n!!!:\nLast.\nPart One:\nAgain"
    source = db.create_prompt(
        project["id"],
        "Outline",
        system_prompt=system,
        user_prompt=user,
        few_shot_examples=[{"input": "example"}],
        modules_config={"enabled": True},
    )

    result = PromptImprover(db).standardize_to_xml(source["id"])

    child = db.get_prompt(result["id"])
    assert child["parent_version_id"] == source["id"]
    assert child["version_number"] == source["version_number"] + 1
    assert child["system_prompt"] == result["system_prompt"]
    assert child["user_prompt"] == result["user_prompt"]
    instructions = fromstring(child["user_prompt"])
    assert instructions.tag == "instructions"
    assert (instructions.text or "").strip() == "Opening & context"
    assert [e.tag for e in instructions] == ["part_one", "empty", "section", "part_one"]
    assert [e.text for e in instructions] == ["Read <a> & <b>\nThen continue.", None, "Last.", "Again"]
    system_doc = fromstring(child["system_prompt"])
    assert [e.tag for e in system_doc] == ["role", "capabilities"]
    assert system_doc.findtext("capabilities") == system
    assert child["few_shot_examples"] == source["few_shot_examples"]
    assert child["modules_config"] == source["modules_config"]
    assert db.get_prompt(source["id"]) == source


def test_standardize_a_prompt_without_section_headings(isolated_db):
    project = isolated_db.create_project("Plain XML", user_id="owner")
    source = isolated_db.create_prompt(project["id"], "Plain", user_prompt="First\nSecond & third")
    result = PromptImprover(isolated_db).standardize_to_xml(source["id"])
    assert fromstring(result["user_prompt"]).text == "First\nSecond & third"
    assert fromstring(result["system_prompt"]).findtext("capabilities") == ""


@pytest.mark.parametrize("field", ["system_prompt", "user_prompt"])
def test_unrepresentable_xml_preserves_original_version(isolated_db, field):
    project = isolated_db.create_project("XML controls", user_id="owner")
    source = isolated_db.create_prompt(project["id"], "Control", **{field: "Before\x01after"})
    with pytest.raises(DatabaseError, match="XML 1.0 cannot represent"):
        PromptImprover(isolated_db).standardize_to_xml(source["id"])
    assert [p["id"] for p in isolated_db.list_prompt_versions(project["id"], "Control")] == [source["id"]]


def test_standardize_uses_rendered_text_from_a_structured_source(isolated_db):
    project = isolated_db.create_project("Structured XML", user_id="owner")
    parent = isolated_db.create_prompt(
        project["id"],
        "Research",
        prompt_format="structured",
        prompt_schema_version=1,
        prompt_definition=_make_prompt_definition_payload("Compare A & B"),
    )
    child = isolated_db.get_prompt(PromptImprover(isolated_db).standardize_to_xml(parent["id"])["id"])
    assert child["prompt_format"] == "legacy"
    assert fromstring(child["system_prompt"]).findtext("capabilities") == parent["system_prompt"]
    assert fromstring(child["user_prompt"]).text == parent["user_prompt"]
    assert isolated_db.get_prompt(parent["id"]) == parent
