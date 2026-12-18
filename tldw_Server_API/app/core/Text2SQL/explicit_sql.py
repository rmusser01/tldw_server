"""Explicit SQL input shared by the REST endpoint and default RAG service."""

import re

SQL_INPUT_DESCRIPTION = "Provide one read-only SQL statement beginning with SELECT or WITH."


class SqlInputRequired(ValueError):
    """The active generator only accepts explicit SQL."""


class ExplicitSqlGenerator:
    """Pass explicit SQL to the core service for validation and budgeting."""

    @staticmethod
    def accepts(query: str) -> bool:
        """Recognize the initial keyword without parsing or authorizing a statement."""
        return re.match(r"(?:SELECT|WITH)\b", query.lstrip(), flags=re.IGNORECASE) is not None

    async def generate(self, *, query: str, target_id: str) -> dict[str, str]:
        """Return a statement for SqlGuard or report the required input format."""
        if not self.accepts(query):
            raise SqlInputRequired(SQL_INPUT_DESCRIPTION)
        return {"sql": query.strip()}
