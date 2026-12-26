"""File table CSV keeps its newline convention while sharing cell protection."""

import csv
import json
from io import StringIO

import pytest

from tldw_Server_API.app.core.File_Artifacts.adapters.data_table_adapter import DataTableAdapter

pytestmark = pytest.mark.unit


def test_table_csv_protects_text_but_retains_native_numbers() -> None:
    adapter = DataTableAdapter()
    payload = {"columns": [" @name", "count", "empty"], "rows": [["\n =a\nb", -2, None]]}
    text = adapter.export(payload, format="csv").content.decode()
    assert list(csv.reader(StringIO(text, newline=""))) == [
        ["' @name", "count", "empty"],
        ["'  =a b", "-2", ""],
    ]
    assert json.loads(adapter.export(payload, format="json").content) == [
        {" @name": "\n =a\nb", "count": -2, "empty": None}
    ]
