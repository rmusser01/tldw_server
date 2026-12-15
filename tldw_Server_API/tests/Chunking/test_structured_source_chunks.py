"""Source coordinates and rendered content at the structured chunking entry points."""

import json
import unicodedata

import defusedxml.ElementTree as SafeET
import pytest
from defusedxml import minidom
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import Chunker, ChunkingMethod, improved_chunking_process
from tldw_Server_API.app.core.Chunking.strategies.json_xml import JSONChunkingStrategy


def _joined_spans(prefix, tokens, separator):
    start = len(prefix)
    expected = []
    for token in tokens:
        expected.append((start, start + len(token), token))
        start += len(token) + len(separator)
    return expected


@pytest.mark.parametrize(
    ("prefix", "suffix", "key"),
    [
        (" \n [ ", " ] ", "data"),
        (r'{ "other": "\u0061", "d\u0061ta" : [ ', ' ], "last": 3 }', "data"),
        (r'{ "first": 33, "quo\"te" : [ ', " ] }", 'quo"te'),
    ],
)
def test_json_values_keep_their_spelling_and_distinct_source_positions(prefix, suffix, key):
    tokens = [r'"a\"],{b"', r'"\u00e9"', '""', '"é"', '"é"', "-3.10e+2", '{"x":[true, null]}']
    separator = ", \n\t "
    source = prefix + separator.join(tokens) + suffix
    options = {"method": "json", "max_size": 1, "overlap": 0, "chunkable_key": key}
    rows = improved_chunking_process(source, options)
    assert [(r["metadata"]["start_index"], r["metadata"]["end_index"], r["text"]) for r in rows] == _joined_spans(
        prefix, tokens, separator
    )
    assert [json.loads(row["text"]) for row in rows] == [json.loads(token) for token in tokens]


def test_json_escaped_nested_object_preserves_full_pairs_and_overlapping_ranges():
    prefix = r'{ "d\u0061ta" : { '
    pairs = [r'"ke\"y" : "first"', r'"é" : {"s": "},"}', r'"k\u0065y" : -0']
    separator = " , \n"
    source = prefix + separator.join(pairs) + " } }"
    results = Chunker().chunk_text_with_metadata(source, method="json", max_size=2, overlap=1)
    spans = _joined_spans(prefix, pairs, separator)
    expected = [(spans[i][0], spans[min(i + 1, 2)][1]) for i in range(3)]
    assert [(r.metadata.start_char, r.metadata.end_char, r.text) for r in results] == [
        (start, end, source[start:end]) for start, end in expected
    ]
    assert [json.loads("{" + row.text + "}") for row in results] == [
        {'ke"y': "first", "é": {"s": "},"}},
        {"é": {"s": "},"}, "key": 0},
        {"key": 0},
    ]


@given(st.lists(st.text(max_size=18), min_size=1, max_size=7), st.booleans())
@settings(max_examples=35, deadline=None)
def test_json_string_offsets_are_independent_of_escape_spelling(values, ascii_only):
    tokens = [json.dumps(value, ensure_ascii=ascii_only) for value in values]
    separator = "\n ,\t"
    prefix = "[ \n"
    source = prefix + separator.join(tokens) + "\t]"
    results = JSONChunkingStrategy().chunk_with_metadata(source, max_size=1, overlap=0)
    assert [(row.metadata.start_char, row.metadata.end_char, row.text) for row in results] == _joined_spans(
        prefix, tokens, separator
    )


XML_PREFIX = '<?xml version="1.0"?>\r\n<r a="same" other="é🙂">'
XML_SOURCE = XML_PREFIX + "same<b a='same'>A&amp;É</b>same<c><![CDATA[<é&🙂>]]></c><d>&#x1F642;</d>\r\n</r>"
XML_SLOTS = [
    ("same", XML_SOURCE.index("same<b"), "same"),
    ("A&É", XML_SOURCE.index("A&amp;É"), "A&amp;É"),
    ("same", XML_SOURCE.index("same<c"), "same"),
    ("<é&🙂>", XML_SOURCE.index("<é&🙂>"), "<é&🙂>"),
    ("🙂", XML_SOURCE.index("&#x1F642;"), "&#x1F642;"),
]


def test_xml_decoded_text_and_explicit_source_slices_share_lexical_coordinates():
    options = {"method": "xml", "max_size": 1, "overlap": 0, "include_paths": False}
    chunker = Chunker()
    rendered = chunker.chunk_text_with_metadata(XML_SOURCE, **options)
    raw = chunker.chunk_text_with_metadata(XML_SOURCE, **options, align_text_to_source=True)
    assert [(r.text, r.metadata.start_char, r.metadata.end_char) for r in rendered] == [
        (decoded, start, start + len(lexical)) for decoded, start, lexical in XML_SLOTS
    ]
    assert [r.text for r in raw] == [lexical for _, _, lexical in XML_SLOTS]
    assert chunker.chunk_text(XML_SOURCE, **options) == [decoded for decoded, _, _ in XML_SLOTS]


def test_xml_ingestion_formats_decoded_content_and_retains_the_source_envelope():
    options = {"method": "xml", "max_size": 100, "overlap": 0}
    (row,) = improved_chunking_process(XML_SOURCE, options)
    assert row["text"] == "\n".join(decoded for decoded, _, _ in XML_SLOTS)
    (explicit_decoded,) = improved_chunking_process(XML_SOURCE, {**options, "align_text_to_source": False})
    assert explicit_decoded["text"] == row["text"]
    start = XML_SLOTS[0][1]
    end = XML_SLOTS[-1][1] + len(XML_SLOTS[-1][2])
    assert (row["metadata"]["start_index"], row["metadata"]["end_index"]) == (start, end)
    (raw,) = improved_chunking_process(XML_SOURCE, {**options, "align_text_to_source": True})
    assert raw["text"] == XML_SOURCE[start:end]
    (labelled,) = improved_chunking_process(XML_SOURCE, {**options, "include_paths": True})
    assert "[r/b[tail]]: same" in labelled["text"]


def test_xml_adjacent_text_sections_exclude_outer_markup_and_normalize_line_endings():
    source = "<r><!--lead--><![CDATA[🙂]]> &amp;\r\n<?p i?><![CDATA[z]]><!--end--></r>"
    (row,) = Chunker().chunk_text_with_metadata(source, method="xml", max_size=20, overlap=0, include_paths=False)
    assert row.text == "🙂 &\nz"
    assert (row.metadata.start_char, row.metadata.end_char) == (source.index("🙂"), source.index("z]]>") + 1)


def _tree(element):
    return (element.tag, element.attrib, element.text, element.tail, [_tree(child) for child in element])


@pytest.mark.parametrize("route", ["plain", "generator", "metadata", "ingestion"])
def test_xml_fragments_preserve_root_identity_repeated_parents_attributes_and_namespaces(route):
    source = (
        '<r xmlns:n="https://example.org/ns/v1" xml:lang="fr">Introduction '
        '<n:group id="a"><n:x n:key="one">First</n:x> tail</n:group> '
        '<n:group id="b"><n:x n:key="two">Second</n:x></n:group> final</r>'
    )
    options = {"method": "xml", "max_size": 40, "overlap": 0, "output_format": "xml"}
    chunker = Chunker()
    if route == "plain":
        chunks = chunker.chunk_text(source, **options)
    elif route == "generator":
        chunks = list(chunker.chunk_text_generator(source, **options))
    elif route == "metadata":
        chunks = [row.text for row in chunker.chunk_text_with_metadata(source, **options)]
    else:
        chunks = [row["text"] for row in improved_chunking_process(source, options)]
    (fragment,) = chunks
    assert _tree(SafeET.fromstring(fragment)) == _tree(SafeET.fromstring(source))


def test_split_xml_fragments_project_only_the_selected_original_branches():
    source = '<r title="R"><g id="a"><x>One</x></g><g id="b"><x>Two</x> tail</g></r>'
    fragments = Chunker().chunk_text(source, method="xml", max_size=1, overlap=0, output_format="xml")
    expected = [
        '<r title="R"><g id="a"><x>One</x></g></r>',
        '<r title="R"><g id="b"><x>Two</x></g></r>',
        '<r title="R"><g id="b"><x/> tail</g></r>',
    ]
    assert [_tree(SafeET.fromstring(f)) for f in fragments] == [_tree(SafeET.fromstring(f)) for f in expected]


@pytest.mark.parametrize("method", [ChunkingMethod.XML, '"XML"'])
def test_ingestion_resolves_the_same_xml_method_aliases_as_the_chunker(method):
    options = {"method": method, "max_size": 10, "overlap": 0}
    (row,) = improved_chunking_process("<r><i>A&amp;B</i><i>C</i></r>", options)
    assert row["text"] == "A&B\nC"


def test_overlapping_fragments_preserve_two_distinct_namespaced_parents_in_one_window():
    root = '<r xmlns="https://example.org/path/" id="r">'
    source = root + 'start<g id="a"><x>A</x></g> <g id="b"><x>B</x></g><g id="c"><x>C</x></g></r>'
    results = Chunker().chunk_text_with_metadata(source, method="xml", max_size=2, overlap=1, output_format="xml")
    expected = [
        root + 'start<g id="a"><x>A</x></g> </r>',
        root + '<g id="a"><x>A</x></g> <g id="b"><x>B</x></g></r>',
        root + '<g id="b"><x>B</x></g><g id="c"><x>C</x></g></r>',
    ]
    assert [_tree(SafeET.fromstring(row.text)) for row in results] == [_tree(SafeET.fromstring(x)) for x in expected]


def test_json_duplicate_chunkable_keys_follow_last_value_and_preserve_lexical_position():
    prefix = r'{ "data": ["old"], "d\u0061ta": [ '
    source = prefix + '"new" ] }'
    (row,) = improved_chunking_process(source, {"method": "json", "max_size": 1, "overlap": 0})
    assert (row["text"], row["metadata"]["start_index"], row["metadata"]["end_index"]) == (
        '"new"',
        len(prefix),
        len(prefix) + len('"new"'),
    )


def test_xml_fragment_inherits_namespace_declarations_used_only_in_attribute_values():
    source = (
        '<r xmlns:v="urn:first"><x kind="v:One">First</x><g xmlns:v="urn:second"><x kind="v:Two">Second</x></g></r>'
    )
    for size in [1, 10]:
        fragments = Chunker().chunk_text(source, method="xml", max_size=size, overlap=0, output_format="xml")
        types = []
        for fragment in fragments:
            for item in minidom.parseString(fragment).getElementsByTagName("x"):
                prefix, local = item.getAttribute("kind").split(":")
                ns_attr = f"xmlns:{prefix}"
                owner = item
                while owner.nodeType == owner.ELEMENT_NODE and not owner.hasAttribute(ns_attr):
                    owner = owner.parentNode
                types.append((owner.getAttribute(ns_attr) if owner.nodeType == owner.ELEMENT_NODE else None, local))
        assert types == [("urn:first", "One"), ("urn:second", "Two")]


@pytest.mark.parametrize(
    ("method", "source", "expected_tokens"),
    [
        ("json", '["A\u030a", "later", "\u0344"]', ['"Å"', '"later"', '"\u0308\u0301"']),
        ("xml", "<r><a>A\u030a</a><b>later&amp;x</b><c>\u0344</c></r>", ["Å", "later&amp;x", "\u0308\u0301"]),
        ("json", '["A\u030a", "later"]', ['"A\u030a"', '"later"']),
        ("xml", "<r><a>A\u030a</a><b>later&amp;x</b></r>", ["A\u030a", "later&amp;x"]),
    ],
)
def test_ingestion_alignment_indexes_the_same_unicode_buffer_as_the_chunker(method, source, expected_tokens):
    normalized = unicodedata.normalize("NFC", source)
    buffer = normalized if len(normalized) == len(source) else source
    rows = improved_chunking_process(
        source, {"method": method, "max_size": 1, "overlap": 0, "align_text_to_source": True}
    )
    assert [row["text"] for row in rows] == expected_tokens
    for row in rows:
        start = row["metadata"]["start_index"]
        end = row["metadata"]["end_index"]
        assert row["text"] == buffer[start:end]
