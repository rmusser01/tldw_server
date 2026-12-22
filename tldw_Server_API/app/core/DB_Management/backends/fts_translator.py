"""
FTS query translator for converting between different full-text search syntaxes.

This module handles the translation between SQLite FTS5 queries and
PostgreSQL tsquery syntax, ensuring that search functionality works
consistently across different database backends.
"""

import re
from typing import Optional

from loguru import logger

MAX_FTS_QUERY_LENGTH = 8192
SQLITE_FTS_OPERATOR_TOKENS = {'AND', 'OR', 'NEAR', 'NOT'}
SQLITE_FTS_SAFE_TOKEN_RE = re.compile(r'^[A-Za-z0-9_]+\*?$')
SQLITE_FTS_COLUMN_TOKEN_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*):(.*)$')


def _is_ascii_identifier_start(char: str) -> bool:
    return char == '_' or 'A' <= char <= 'Z' or 'a' <= char <= 'z'


def _is_ascii_identifier_char(char: str) -> bool:
    return _is_ascii_identifier_start(char) or '0' <= char <= '9'


def _quoted_sqlite_token_start(query: str, start: int) -> int:
    """Return the quote index for phrase tokens, or -1 for plain tokens."""
    index = start + 1 if query[start] == '-' else start
    if index >= len(query):
        return -1
    if query[index] == '"':
        return index
    if not _is_ascii_identifier_start(query[index]):
        return -1

    index += 1
    while index < len(query) and _is_ascii_identifier_char(query[index]):
        index += 1

    if index + 1 < len(query) and query[index] == ':' and query[index + 1] == '"':
        return index + 1
    return -1


def _quoted_sqlite_token_end(query: str, quote_index: int) -> int:
    """Return the end-exclusive phrase token index, honoring doubled quotes."""
    index = quote_index + 1
    while index < len(query):
        if query[index] != '"':
            index += 1
            continue
        if index + 1 < len(query) and query[index + 1] == '"':
            index += 2
            continue
        return index + 1
    return -1


def _tokenize_sqlite_fts_query(query: str) -> list[str]:
    """Tokenize SQLite FTS5 input linearly without regex backtracking."""
    parts: list[str] = []
    index = 0
    query_length = len(query)

    while index < query_length:
        while index < query_length and query[index].isspace():
            index += 1
        if index >= query_length:
            break

        quote_index = _quoted_sqlite_token_start(query, index)
        if quote_index != -1:
            token_end = _quoted_sqlite_token_end(query, quote_index)
            if token_end != -1:
                if query[token_end : token_end + 1] == "*":
                    token_end += 1
                parts.append(query[index:token_end])
                index = token_end
                continue

        if query[index] in "()":
            parts.append(query[index])
            index += 1
            continue

        token_start = index
        while index < query_length and not query[index].isspace() and query[index] not in "()":
            index += 1
        parts.append(query[token_start:index])

    return parts


_POSTGRES_OPERATORS = {"AND": "&", "OR": "|", "NOT": "& !", "NEAR": "<->", "+": "<->"}
_SQLITE_OPERATORS = {"&": "AND", "|": "OR", "<->": "+", "<1>": "+"}
# Consume a quoted operand in one pass, including doubled delimiters. This
# prevents punctuation inside it from triggering a dialect switch.
_EXPRESSION_TOKEN = re.compile(
    r'-?"(?:[^"]|"")*"\*?'
    r"|'(?:[^'\\]|''|\\.)*'(?::\*)?"
    r"|<->|<\d+>|[()&|!]"
    r'|[^\s()&|!<"]+|\S'
)


def _expression_tokens(query: str) -> list[str]:
    """Split an expression at operators, even where whitespace is omitted."""
    return _EXPRESSION_TOKEN.findall(query)


_TSQUERY_DISTANCE_RE = re.compile(r"<(?:-|\d+)>")
_TSQUERY_PREFIX_PREDECESSORS = frozenset({"(", "&", "|", "!", "<->"})
_TSQUERY_NON_OPERANDS = frozenset({")", "&", "|", "<->"})


def _is_tsquery_distance(lexeme: str) -> bool:
    return _TSQUERY_DISTANCE_RE.fullmatch(lexeme) is not None


def _has_tsquery_syntax(query: str) -> bool:
    """Recognize PostgreSQL syntax only outside double-quoted operands."""
    tokens = _expression_tokens(query)
    for index, lexeme in enumerate(tokens):
        if lexeme in {"&", "|"} or _is_tsquery_distance(lexeme) or lexeme.endswith(":*"):
            return True
        if lexeme == "!":
            prev = tokens[index - 1] if index > 0 else None
            lookahead = index + 1
            while lookahead < len(tokens) and tokens[lookahead] == "!":
                lookahead += 1
            nxt = tokens[lookahead] if lookahead < len(tokens) else None
            prev_allows_prefix = (
                prev is None
                or prev in _TSQUERY_PREFIX_PREDECESSORS
                or _is_tsquery_distance(prev)
            )
            next_is_operand = (
                nxt is not None
                and nxt not in _TSQUERY_NON_OPERANDS
                and not _is_tsquery_distance(nxt)
            )
            if prev_allows_prefix and next_is_operand:
                return True
        elif len(tokens) == 1 and len(lexeme) >= 3 and lexeme.startswith("'") and lexeme.endswith("'"):
            return True
    return False


class FTSQueryTranslator:
    """
    Translates full-text search queries between different database syntaxes.

    Supports conversion between:
    - SQLite FTS5 MATCH syntax
    - PostgreSQL to_tsquery syntax
    """

    @staticmethod
    def _sanitize_query(query: str) -> str:
        """Normalize and bound query length before regex processing."""
        if not query:
            return ''
        normalized = query.strip()
        if not normalized:
            return ''
        if len(normalized) > MAX_FTS_QUERY_LENGTH:
            logger.warning(
                'FTS query length {} exceeds max {}; truncating',
                len(normalized),
                MAX_FTS_QUERY_LENGTH,
            )
            normalized = normalized[:MAX_FTS_QUERY_LENGTH]
        return normalized

    @staticmethod
    def sqlite_to_postgres(fts5_query: str, language: str = "english") -> str:
        """Translate search terms and Boolean operators into a parameter for to_tsquery.

        Operators inside a phrase are data. Quoted words are ordered, with
        any trailing prefix applying to the last word of the phrase only.
        """
        query = FTSQueryTranslator._sanitize_query(fts5_query)
        parts: list[str] = []
        after_operand = False
        tokens = _expression_tokens(query)
        close_negation_at = -1
        for index, lexeme in enumerate(tokens):
            if index == close_negation_at:
                parts.append(")")
            if lexeme == "NEAR" and index + 1 < len(tokens) and tokens[index + 1] == "(":
                # Unordered FTS5 distance groups have no single tsquery equivalent.
                return ""
            if lexeme == ")":
                parts.append(lexeme)
                after_operand = True
                continue
            if lexeme in _POSTGRES_OPERATORS:
                parts.append(_POSTGRES_OPERATORS[lexeme])
                if lexeme == "NOT":
                    # In FTS5 a phrase or implicit conjunction binds more tightly
                    # than binary NOT. PostgreSQL's unary ! binds first instead.
                    end = index + 1
                    while end < len(tokens):
                        word = tokens[end]
                        if word in {"AND", "OR", "NOT", "(", ")"} or word.startswith("-"):
                            break
                        end += 1
                    if end > index + 2:
                        parts.append("(")
                        close_negation_at = end
                after_operand = False
                continue

            if after_operand:
                parts.append("&")
            if lexeme == "(":
                parts.append(lexeme)
                after_operand = False
                continue

            negative = lexeme.startswith("-") and len(lexeme) > 1
            if negative:
                lexeme = lexeme[1:]
            prefix = lexeme.endswith("*")
            if prefix:
                lexeme = lexeme[:-1]
            if lexeme.startswith('"'):
                words = re.findall(r"\w+", lexeme)
                if not words:
                    return ""
                operand = "(" + " <-> ".join(words) + (":*" if prefix else "") + ")"
            else:
                # A hyphenated term is a single tsquery input lexeme. Keep
                # punctuation such as apostrophes inside a quoted lexeme.
                if not re.fullmatch(r"[\w-]+", lexeme):
                    lexeme = "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"
                operand = lexeme + (":*" if prefix else "")
            parts.append(("!" if negative else "") + operand)
            after_operand = True
        if close_negation_at == len(tokens):
            parts.append(")")
        return " ".join(parts)

    @staticmethod
    def postgres_to_sqlite(tsquery: str) -> str:
        """Translate tsquery operators to FTS5, including ordered phrase concatenation.

        FTS5 has only binary NOT. A complement without a positive operand,
        weighted lexemes and non-adjacent distances have no exact equivalent.
        The empty FTS5 phrase matches nothing in those cases.
        """
        parts: list[str] = []
        depth = 0
        after_operand = False
        query = FTSQueryTranslator._sanitize_query(tsquery)
        for lexeme in _expression_tokens(query):
            if lexeme == "(":
                if after_operand or (parts and parts[-1] == "+") or depth >= 32:
                    return '""'
                depth += 1
                parts.append("(")
            elif lexeme == ")":
                if not after_operand or not depth:
                    return '""'
                depth -= 1
                parts.append(")")
            elif lexeme == "!":
                if not parts or parts[-1] != "AND":
                    return '""'
                parts[-1] = "NOT"
            elif lexeme in _SQLITE_OPERATORS:
                if not after_operand or (parts[-1] == ")" and lexeme in {"<->", "<1>"}):
                    return '""'
                parts.append(_SQLITE_OPERATORS[lexeme])
                after_operand = False
            else:
                if lexeme.startswith("<") or after_operand:
                    return '""'
                prefix = lexeme.endswith(":*")
                if prefix:
                    lexeme = lexeme[:-2]
                if lexeme.startswith("'") and lexeme.endswith("'"):
                    lexeme = re.sub(r"\\(.)", r"\1", lexeme[1:-1].replace("''", "'"))
                elif ":" in lexeme:
                    return '""'
                if lexeme in SQLITE_FTS_OPERATOR_TOKENS or not SQLITE_FTS_SAFE_TOKEN_RE.fullmatch(lexeme):
                    lexeme = '"' + lexeme.replace('"', '""') + '"'
                parts.append(lexeme + ("*" if prefix else ""))
                after_operand = True
        if not query:
            return ""
        return " ".join(parts) if not depth and after_operand else '""'

    @staticmethod
    def _quote_sqlite_fts_token(token: str) -> str:
        """Quote FTS5 tokens that contain punctuation with query semantics."""
        if not token or SQLITE_FTS_SAFE_TOKEN_RE.fullmatch(token):
            return token

        suffix = '*' if token.endswith('*') and len(token) > 1 else ''
        token_body = token[:-1] if suffix else token
        escaped = token_body.replace('"', '""')
        return f'"{escaped}"{suffix}'

    @staticmethod
    def _normalize_sqlite_query(
        query: str,
        column_aliases: Optional[dict[str, str]] = None,
    ) -> str:
        """Protect plain text SQLite FTS5 searches from punctuation parsing."""
        if not column_aliases and re.match(r"NEAR\s*\(", query):
            return query
        parts = _tokenize_sqlite_fts_query(query)
        normalized_parts: list[str] = []
        after_exclusion = False
        for part in parts:
            if part in SQLITE_FTS_OPERATOR_TOKENS or part in {"(", ")", "+"}:
                normalized_parts.append(part)
                after_exclusion = False
                continue

            negative = part.startswith("-") and len(part) > 1 and bool(normalized_parts)
            if after_exclusion and not negative:
                # FTS5 implicit AND binds before NOT. A minus excludes only the next term.
                normalized_parts.append("AND")
            after_exclusion = negative
            if negative:
                # FTS5 NOT is binary. "AND NOT" and "OR NOT" both fail
                # to parse, and the latter has no positive left operand.
                if normalized_parts[-1] == "AND":
                    normalized_parts.pop()
                if not normalized_parts or normalized_parts[-1] in {"(", "OR", "NOT"}:
                    return '""'
                normalized_parts.append("NOT")
                part = part[1:]

            column_match = SQLITE_FTS_COLUMN_TOKEN_RE.fullmatch(part)
            scope = ""
            if column_match:
                column, part = column_match.groups()
                if column_aliases:
                    column = column_aliases.get(column.lower(), "")
                if column:
                    scope = f"{column}:"
            if not (part.startswith('"') and part.removesuffix("*").endswith('"')):
                part = FTSQueryTranslator._quote_sqlite_fts_token(part)
            normalized_parts.append(scope + part)
        return " ".join(normalized_parts)

    @staticmethod
    def normalize_query(
        query: str,
        backend: str,
        sqlite_column_aliases: Optional[dict[str, str]] = None,
    ) -> str:
        """
        Normalize a query for a specific backend.

        This function attempts to detect the query format and convert
        it to the appropriate backend syntax.

        Args:
            query: Search query in unknown format
            backend: Target backend ('sqlite' or 'postgresql')
            sqlite_column_aliases: Optional SQLite FTS5 column name aliases

        Returns:
            Normalized query for the target backend
        """
        query = FTSQueryTranslator._sanitize_query(query)
        if not query:
            return ''

        is_postgres = _has_tsquery_syntax(query)
        if backend == "postgresql":
            return query if is_postgres else FTSQueryTranslator.sqlite_to_postgres(query)
        if backend == "sqlite":
            if is_postgres:
                return FTSQueryTranslator.postgres_to_sqlite(query)
            return FTSQueryTranslator._normalize_sqlite_query(query, sqlite_column_aliases)
        return query

    @staticmethod
    def extract_search_terms(query: str) -> list[str]:
        """
        Extract individual search terms from a query.

        Args:
            query: FTS query in any format

        Returns:
            List of search terms
        """
        query = FTSQueryTranslator._sanitize_query(query)
        if not query:
            return []

        # Remove operators
        cleaned = re.sub(r'[&|!<>\-*:()]', ' ', query)
        cleaned = re.sub(r'\s+', ' ', cleaned)

        # Extract quoted phrases
        phrases = re.findall(r'"([^"]*)"', query)

        # Extract individual words
        words = cleaned.split()

        # Combine and deduplicate
        terms = list(set(words + phrases))
        return [term for term in terms if term]


class FTSRankNormalizer:
    """
    Normalizes ranking scores between different FTS implementations.

    SQLite FTS5 uses BM25 ranking, while PostgreSQL uses ts_rank.
    This class provides methods to normalize scores for consistent
    ranking across backends.
    """

    @staticmethod
    def normalize_score(
        score: float,
        backend: str,
        max_score: Optional[float] = None
    ) -> float:
        """
        Normalize a ranking score to [0, 1] range.

        Args:
            score: Raw ranking score
            backend: Backend that generated the score
            max_score: Maximum score in result set (for normalization)

        Returns:
            Normalized score between 0 and 1
        """
        if backend == 'sqlite':
            # SQLite FTS5 BM25 scores are typically negative
            # More negative = better match
            if score >= 0:
                return 0.0

            # Convert negative score to positive
            # and normalize
            positive_score = abs(score)

            if max_score:
                max_positive = abs(max_score) if max_score < 0 else 1.0
                return min(1.0, positive_score / max_positive)
            else:
                # Use empirical range for BM25
                return min(1.0, positive_score / 10.0)

        elif backend == 'postgresql':
            # PostgreSQL ts_rank returns positive scores
            # Higher = better match
            if score <= 0:
                return 0.0

            if max_score and max_score > 0:
                return min(1.0, score / max_score)
            else:
                # ts_rank typically returns values < 1
                return min(1.0, score)

        else:
            # Unknown backend, assume linear scale
            if max_score and max_score != 0:
                return abs(score / max_score)
            return min(1.0, abs(score))

    @staticmethod
    def compare_rankings(
        results_a: list[tuple[str, float]],
        results_b: list[tuple[str, float]],
        backend_a: str,
        backend_b: str
    ) -> float:
        """
        Compare ranking consistency between two backends.

        Args:
            results_a: List of (doc_id, score) from backend A
            results_b: List of (doc_id, score) from backend B
            backend_a: Name of backend A
            backend_b: Name of backend B

        Returns:
            Similarity score between 0 and 1
        """
        # Create rank dictionaries
        rank_a = {doc_id: i for i, (doc_id, _) in enumerate(results_a)}
        rank_b = {doc_id: i for i, (doc_id, _) in enumerate(results_b)}

        # Find common documents
        common_docs = set(rank_a.keys()) & set(rank_b.keys())

        if not common_docs:
            return 0.0

        # Calculate Spearman's rank correlation
        n = len(common_docs)
        rank_diff_squared = sum(
            (rank_a[doc] - rank_b[doc]) ** 2
            for doc in common_docs
        )

        # Spearman's rho
        rho = 1 - (6 * rank_diff_squared) / (n * (n**2 - 1))

        # Convert to [0, 1] where 1 = perfect agreement
        return (rho + 1) / 2


# Example usage and testing


# A quoted phrase (the closing quote may still be untyped) or a bare chunk: the
# split the WebUI uses to highlight hits (useRevealFirstSearchHit.ts).
_NOTE_SEARCH_PART_RE = re.compile(r'"([^"]*)("?)|([^\s"]+)')
_NOTE_SEARCH_MAX_PHRASES = 64


def note_search_phrases(term: str) -> tuple[list[list[str]], bool]:
    """Split search box text into phrases and say whether the last is a prefix.

    Notes search uses these rules for all text; flashcard and chat search use
    them for plain text (see ``uses_search_operators``).

    Quoted text is one phrase; every other whitespace-separated chunk is its
    own, and a note must hold every phrase, in any order. A phrase is a list of
    words (runs of letters, digits and underscores, as the index splits text),
    so quotes and punctuation never reach MATCH or tsquery syntax. The last
    phrase is a prefix unless a closing quote ends it, so the box matches while
    the reader types: 'videogame n' finds 'videogame notes'.
    """
    phrases: list[list[str]] = []
    prefix = False
    for match in _NOTE_SEARCH_PART_RE.finditer(str(term or "")[:MAX_FTS_QUERY_LENGTH]):
        quoted, closed, bare = match.groups()
        words = re.findall(r"\w+", bare if quoted is None else quoted)
        if words:
            phrases.append(words)
            prefix = quoted is None or not closed
            if len(phrases) == _NOTE_SEARCH_MAX_PHRASES:
                break
    return phrases, prefix


def sqlite_note_search_match(term: str) -> str:
    """Return the FTS5 MATCH string every SQLite notes text search uses (see ``note_search_phrases``)."""
    phrases, prefix = note_search_phrases(term)
    if not phrases:
        return '""'  # An empty phrase matches no note.
    parts = ['"' + " ".join(words) + '"' for words in phrases]
    if prefix:
        parts[-1] += "*"
    return " ".join(parts)


def postgres_note_search_tsquery(term: str) -> str:
    """Return the ``to_tsquery`` text every PostgreSQL notes text search uses; empty when there are no words."""
    phrases, prefix = note_search_phrases(term)
    lexemes = [[f"'{word}'" for word in words] for words in phrases]
    if lexemes and prefix:
        lexemes[-1][-1] += ":*"
    return " & ".join("(" + " <-> ".join(words) + ")" for words in lexemes)


# FTS syntax a search box passes through: upper-case boolean and proximity
# operators, -word, column:word, word*, parentheses and the tsquery operators.
_SEARCH_OPERATOR_RE = re.compile(r"[*()^&|]|\s\+(?=\s)|<->|<\d+>|(?:^|\s)!(?=[\w(])|(?:^|\s)-\S|\b[A-Za-z_]\w*:\S|\b(?:AND|OR|NOT|NEAR)\b")


def uses_search_operators(term: str) -> bool:
    """Whether search box text uses FTS operators rather than plain words.

    Prose punctuation (``it's``, ``c++``, ``hello!``, ``re: budget``) and quotes
    are plain text, which follows ``note_search_phrases``. Only a leading
    exclamation mark on a term or group indicates a tsquery complement.
    """
    return _SEARCH_OPERATOR_RE.search(str(term or "")) is not None


def sqlite_match_expression(term: str) -> str:
    """Translate tsquery for callers that already accept native FTS5 and handle its literal fallback."""
    query = FTSQueryTranslator._sanitize_query(term)
    if _has_tsquery_syntax(query):
        return FTSQueryTranslator.postgres_to_sqlite(query)
    if any(part.startswith("-") and len(part) > 1 for part in _tokenize_sqlite_fts_query(query)[1:]):
        return FTSQueryTranslator._normalize_sqlite_query(query)
    return query


def sqlite_fts_rejected(query: str, error: Exception) -> bool:
    """Whether ``error`` is SQLite FTS5 rejecting the syntax of ``query``, not a locked or broken database."""
    message = str(error)
    unknown_column = message.removeprefix("no such column: ")
    return (
        message.startswith(("fts5: syntax error near ", "unknown special query"))
        or message == "unterminated string"
        or (message.startswith("no such column: ") and bool(unknown_column) and unknown_column in query)
    )


def postgres_search_tsquery(term: str) -> str:
    """Return ``to_tsquery`` text for a search box that also takes FTS operators.

    Plain text follows the search box rules (``postgres_note_search_tsquery``);
    text with operators is translated as before (``FTSQueryTranslator.normalize_query``).
    """
    if uses_search_operators(term):
        return FTSQueryTranslator.normalize_query(term, "postgresql")
    return postgres_note_search_tsquery(term)


if __name__ == "__main__":
    # Test query translations
    translator = FTSQueryTranslator()

    test_queries = [
        ('python programming', 'postgresql'),
        ('"exact phrase" near tutorial', 'postgresql'),
        ('python* OR java*', 'postgresql'),
        ('-deprecated python', 'postgresql'),
        ('python & java | ruby', 'sqlite'),
        ('!old <-> version:*', 'sqlite'),
    ]

    print("Query Translation Tests:")
    print("-" * 50)

    for query, target in test_queries:
        result = translator.normalize_query(query, target)
        print(f"Original: {query}")
        print(f"Target: {target}")
        print(f"Result: {result}")
        print()

    # Test rank normalization
    normalizer = FTSRankNormalizer()

    sqlite_scores = [(-5.2, 'doc1'), (-3.8, 'doc2'), (-7.1, 'doc3')]
    pg_scores = [(0.8, 'doc1'), (0.6, 'doc2'), (0.9, 'doc3')]

    print("Rank Normalization Tests:")
    print("-" * 50)

    for score, doc_id in sqlite_scores:
        normalized = normalizer.normalize_score(score, 'sqlite', max_score=-7.1)
        print(f"SQLite {doc_id}: {score} -> {normalized:.2f}")

    print()

    for score, doc_id in pg_scores:
        normalized = normalizer.normalize_score(score, 'postgresql', max_score=0.9)
        print(f"PostgreSQL {doc_id}: {score} -> {normalized:.2f}")
