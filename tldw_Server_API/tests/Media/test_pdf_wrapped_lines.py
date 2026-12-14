"""Guard boundary handling and cumulative string work during PDF reflow."""

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

pytestmark = pytest.mark.unit


def test_list_boundaries_and_structural_lines():
    source = (
        "Hello  inter-\nnational\n你好\n世界\n\n"
        "  -  first  word-\nwrap\n  hanging  indent\n続\nき\n"
        "2. next\nAgain\n# Title\n\n~~~\na-\nb\n~~~\n"
        "- last\nitem\n"
    )
    assert pdf.normalize_pdf_text_for_storage(source) == (
        "Hello international 你好世界\n\n"
        "  -  first  wordwrap\n  hanging  indent 続き\n"
        "2. next Again\n# Title\n\n~~~\na-\nb\n~~~\n- last item"
    )


@pytest.mark.parametrize("prefix", ["", "- "])
def test_join_work_scales_with_input(monkeypatch, prefix):
    """Sum operand lengths at join boundaries, independent of machine speed."""
    check = pdf._should_join_without_space
    operands = []

    def record(left, right):
        operands.append(len(left) + len(right))
        return check(left, right)

    monkeypatch.setattr(pdf, "_should_join_without_space", record)
    for count in (100, 1000, 2000):
        operands.clear()
        lines = ["a" * 80] * count
        source = prefix + "\n".join(lines)
        assert pdf.normalize_pdf_text_for_storage(source) == prefix + " ".join(lines)
        assert len(operands) == count - 1
        assert sum(operands) <= 2 * len(source)
