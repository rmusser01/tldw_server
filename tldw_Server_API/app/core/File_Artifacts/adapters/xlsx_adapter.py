from __future__ import annotations

import re
import sys
from io import BytesIO
from typing import Any, ClassVar

from tldw_Server_API.app.core.exceptions import FileArtifactsError, FileArtifactsValidationError
from tldw_Server_API.app.core.File_Artifacts.adapters.base import ExportResult, ValidationIssue


class XlsxAdapter:
    file_type = "xlsx"
    export_formats: ClassVar[set[str]] = {"xlsx"}
    _INVALID_SHEET_NAME_CHARS: ClassVar[set[str]] = set(r":\/?*[]")
    _INVALID_XML_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

    def normalize(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "sheets" not in payload and "columns" in payload and "rows" in payload:
            payload = {
                "sheets": [
                    {
                        "name": payload.get("name") or "Sheet1",
                        "columns": payload.get("columns"),
                        "rows": payload.get("rows"),
                    }
                ]
            }
        sheets = payload.get("sheets")
        if not isinstance(sheets, list):
            raise FileArtifactsValidationError("sheets_required")
        normalized_sheets = []
        for sheet in sheets:
            if not isinstance(sheet, dict):
                raise FileArtifactsValidationError("sheet_must_be_object")
            name = sheet.get("name") or "Sheet1"
            columns = sheet.get("columns")
            rows = sheet.get("rows")
            if columns is None or rows is None:
                raise FileArtifactsValidationError("columns_and_rows_required")
            if not isinstance(columns, list) or not isinstance(rows, list):
                raise FileArtifactsValidationError("columns_rows_must_be_lists")
            normalized_sheets.append(
                {
                    "name": str(name),
                    "columns": [str(col) for col in columns],
                    "rows": [list(row) if isinstance(row, (list, tuple)) else row for row in rows],
                }
            )
        return {"sheets": normalized_sheets}

    def validate(self, structured: dict[str, Any]) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        sheets = structured.get("sheets")
        if not isinstance(sheets, list) or not sheets:
            issues.append(ValidationIssue(code="sheets_required", message="sheets must be a non-empty list", path="sheets"))
            return issues
        for s_idx, sheet in enumerate(sheets):
            if not isinstance(sheet, dict):
                issues.append(ValidationIssue(code="sheet_invalid", message="sheet must be an object", path=f"sheets[{s_idx}]"))
                continue
            name = sheet.get("name")
            if not name or not isinstance(name, str):
                issues.append(ValidationIssue(code="sheet_name_required", message="sheet name is required", path=f"sheets[{s_idx}].name"))
            elif len(name) > 31:
                issues.append(ValidationIssue(code="sheet_name_too_long", message="sheet name must be <= 31 characters", path=f"sheets[{s_idx}].name"))
            elif not self._INVALID_SHEET_NAME_CHARS.isdisjoint(name) or self._INVALID_XML_TEXT.search(name):
                issues.append(
                    ValidationIssue(
                        code="sheet_name_invalid",
                        message="sheet name contains characters Excel does not allow",
                        path=f"sheets[{s_idx}].name",
                    )
                )
            columns = sheet.get("columns")
            rows = sheet.get("rows")
            if not isinstance(columns, list) or not columns:
                issues.append(ValidationIssue(code="columns_required", message="columns must be a non-empty list", path=f"sheets[{s_idx}].columns"))
                continue
            if not isinstance(rows, list):
                issues.append(ValidationIssue(code="rows_required", message="rows must be a list", path=f"sheets[{s_idx}].rows"))
                continue
            issues.extend(self.table_cell_issues(columns, rows, prefix=f"sheets[{s_idx}]."))
            if self._has_duplicate_columns(columns):
                issues.append(
                    ValidationIssue(
                        code="duplicate_columns",
                        message="columns contain duplicates",
                        path=f"sheets[{s_idx}].columns",
                        level="warning",
                    )
                )
            col_len = len(columns)
            for r_idx, row in enumerate(rows):
                if not isinstance(row, list):
                    issues.append(ValidationIssue(code="row_invalid", message="row must be a list", path=f"sheets[{s_idx}].rows[{r_idx}]"))
                    continue
                if len(row) != col_len:
                    issues.append(
                        ValidationIssue(
                            code="row_length_mismatch",
                            message="row length must match columns length",
                            path=f"sheets[{s_idx}].rows[{r_idx}]",
                        )
                    )
        return issues

    @classmethod
    def table_cell_issues(cls, columns: list[Any], rows: list[Any], *, prefix: str = "") -> list[ValidationIssue]:
        """Validate the JSON cells of a sheet or a flat data table at their field paths."""
        issues: list[ValidationIssue] = []

        def check_cells(cells: list[Any], path: str) -> None:
            for idx, value in enumerate(cells):
                if isinstance(value, (dict, list, tuple)):
                    issues.append(ValidationIssue(
                        "xlsx_cell_type_invalid", "XLSX cells require scalar values", f"{path}[{idx}]",
                    ))
                elif isinstance(value, str) and cls._INVALID_XML_TEXT.search(value):
                    issues.append(ValidationIssue(
                        "xlsx_text_invalid", "Text contains characters XLSX cannot store", f"{path}[{idx}]",
                    ))
                elif isinstance(value, (int, float)) and not -sys.float_info.max <= value <= sys.float_info.max:
                    issues.append(ValidationIssue(
                        "xlsx_number_invalid", "Number is outside the XLSX numeric range", f"{path}[{idx}]",
                    ))

        check_cells(columns, f"{prefix}columns")
        for idx, row in enumerate(rows):
            if isinstance(row, list):
                check_cells(row, f"{prefix}rows[{idx}]")
        return issues

    def export(self, structured: dict[str, Any], *, format: str) -> ExportResult:
        if format != "xlsx":
            raise FileArtifactsValidationError("unsupported_format")
        try:
            from openpyxl import Workbook
        except Exception as exc:
            raise FileArtifactsError("xlsx_export_unavailable", detail="xlsx export backend unavailable") from exc

        sheets = structured.get("sheets") or []
        if sheets:
            # Direct downloads and previously queued jobs also reach this writer.
            error = next((issue for issue in self.validate(structured) if issue.level == "error"), None)
            if error is not None:
                raise FileArtifactsValidationError(error.code)
        wb = Workbook()
        default = wb.active
        if sheets:
            # Remove default sheet to avoid empty extra sheet when we add custom sheets.
            wb.remove(default)
        else:
            # Ensure there's always at least one worksheet for empty payloads.
            default.title = "Sheet1"

        for sheet in sheets:
            name = sheet.get("name") or "Sheet1"
            ws = wb.create_sheet(title=str(name)[:31])
            columns = sheet.get("columns") or []
            rows = sheet.get("rows") or []
            ws.append([self._sanitize_spreadsheet_value(c) for c in columns])
            for row in rows:
                ws.append([self._sanitize_spreadsheet_value(c) for c in row])

        buf = BytesIO()
        wb.save(buf)
        data = buf.getvalue()
        return ExportResult(
            status="ready",
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            bytes_len=len(data),
            content=data,
        )

    @staticmethod
    def _sanitize_spreadsheet_value(value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, str):
            stripped = value.lstrip()
            if stripped.startswith(("=", "+", "-", "@")):
                return "'" + value
        return value

    @staticmethod
    def _has_duplicate_columns(columns: list[Any]) -> bool:
        seen = set()
        for col in columns:
            if col in seen:
                return True
            seen.add(col)
        return False
