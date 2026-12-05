"""Exercise actual fixture bodies and document consumption without an app or DB.

Fixed checked-in named source is trusted code, not an untrusted-code sandbox.
Only constructor/config-cache/persistence/provider boundaries are inert. The
dictionary producer Mock supplies handoff input, not an algorithm qualification.
No installed application or SDK module is fabricated or imported.
"""

import ast
import copy
import json
import time
import unittest
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/integration/test_phase1_integration.py"
SERVICE = ROOT / "tldw_Server_API/app/core/Chat/document_generator.py"
RESPONSE = ROOT / "tldw_Server_API/app/core/Chat/response_processor.py"
ERRORS = ROOT / "tldw_Server_API/app/core/exceptions.py"
DB_ERRORS = ROOT / "tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py"


def _named(path, names):
    selected = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            node = copy.deepcopy(node)
            node.decorator_list = []
            selected.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id in names for target in targets):
                selected.append(node)
    return selected


def _actual_namespace():
    namespace = {
        "__name__": "_owned_document_fixture_controls",
        "Enum": Enum,
        "datetime": datetime,
        "time": time,
        "json": json,
        "logger": Mock(),
        "patch": patch,
    }
    service_nodes = _named(SERVICE, {"DocumentType", "_DOCGEN_NONCRITICAL_EXCEPTIONS", "DocumentGeneratorService"})
    service = next(
        node for node in service_nodes if isinstance(node, ast.ClassDef) and node.name == "DocumentGeneratorService"
    )
    methods = {
        "_normalize_conversation_id",
        "get_conversation_context",
        "format_context_for_llm",
        "get_user_prompt_config",
        "generate_document",
        "_call_llm",
        "_save_generated_document",
    }
    service.body = [
        node
        for node in service.body
        if (isinstance(node, ast.FunctionDef) and node.name in methods)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "DEFAULT_PROMPTS" for target in node.targets)
        )
    ]
    groups = (
        (ERRORS, _named(ERRORS, {"ChatAPIError"})),
        (DB_ERRORS, _named(DB_ERRORS, {"CharactersRAGDBError"})),
        (
            RESPONSE,
            _named(
                RESPONSE,
                {
                    "_EXPECTED_CONTENT_EXCEPTIONS",
                    "_safe_getattr",
                    "_safe_str",
                    "_extract_dict_text",
                    "extract_text_from_content",
                },
            ),
        ),
        (SERVICE, service_nodes),
        (SOURCE, _named(SOURCE, {"sample_conversation_data", "TestDocumentGenerationIntegration"})),
    )
    for path, nodes in groups:
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        body = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
        exec(compile(body, str(path), "exec"), namespace)
    return namespace


def _case():
    namespace = _actual_namespace()
    sample = namespace["sample_conversation_data"]()
    store = SimpleNamespace(get_recent_conversation_text=Mock(return_value=[]))
    database = SimpleNamespace(message_store=store, get_conversation_by_id=Mock(), get_messages_for_conversation=Mock())
    service_type = namespace["DocumentGeneratorService"]
    service = service_type.__new__(service_type)
    service.db = database
    service.user_id = "test_user"
    service._prompt_cache = copy.deepcopy(service.DEFAULT_PROMPTS)
    service._save_generated_document = Mock(return_value=1)
    return SimpleNamespace(
        namespace=namespace,
        sample=sample,
        database=database,
        service=service,
        tests=namespace["TestDocumentGenerationIntegration"](),
    )


class Phase1DocumentProjectionFixtureTests(unittest.TestCase):
    def test_original_multiple_types_body_uses_real_document_consumer(self):
        case = _case()
        case.tests.test_generate_multiple_document_types(case.service, case.database, case.sample)
        self.assertEqual(case.service._save_generated_document.call_count, 3)
        contents = [call.kwargs["content"] for call in case.service._save_generated_document.call_args_list]
        self.assertTrue(contents[0].startswith("Timeline:"))
        self.assertTrue(contents[1].startswith("Study Guide:"))
        self.assertTrue(contents[2].startswith("Executive Briefing:"))

    def test_original_processed_body_hands_producer_rows_to_real_consumer(self):
        case = _case()
        # Fixed distinct producer outputs isolate handoff from dictionary internals.
        # They do not implement or qualify ChatDictionaryService replacement logic.
        processed = [
            "Tell me about wyrms in your world",
            "Wyrms are ancient magical creatures that live in mountain castles",
            *[message["content"] for message in case.sample["messages"][2:]],
        ]
        producer = Mock()
        producer.create_dictionary.return_value = 7
        producer.process_text.side_effect = [{"processed_text": content} for content in processed]
        case.tests.test_document_generation_with_processed_text(case.service, producer, case.database, case.sample)
        producer.create_dictionary.assert_called_once_with("Terms", "Replacements")
        producer.add_entry.assert_called_once_with(7, "dragon", "wyrm", False)
        self.assertEqual(
            producer.process_text.call_args_list,
            [unittest.mock.call(message["content"], 1000) for message in case.sample["messages"]],
        )
        case.service._save_generated_document.assert_called_once()
        self.assertEqual(
            case.service._save_generated_document.call_args.kwargs["content"], "Summary with wyrm instead of dragon"
        )
