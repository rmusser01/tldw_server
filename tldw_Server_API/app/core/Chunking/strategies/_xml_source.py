"""Track XML character data and its original lexical coordinates in one parse."""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from xml.etree import ElementTree as ET  # nosec B405 - tree construction/serialization; DefusedXMLParser handles input


@dataclass(slots=True)
class XMLContent:
    element: ET.Element
    is_tail: bool
    start: int
    end: int

    @property
    def text(self) -> str:
        """Return the full decoded field, including mixed-content whitespace."""
        return (self.element.tail if self.is_tail else self.element.text) or ""


def _element_names(name: str) -> tuple[str, str]:
    """Return a qualified XML name and its expanded ElementTree display name."""
    uri, separator, rest = name.partition("}")
    if not separator:
        return name, name
    local, _, prefix = rest.partition("}")
    return (f"{prefix}:{local}" if prefix else local), f"{{{uri}}}{local}"


class _SourceTreeBuilder(ET.TreeBuilder):
    """Associate each ElementTree text/tail field with its character-data events."""

    def __init__(self) -> None:
        super().__init__()
        self.position: Callable[[], int]
        self.parents: dict[ET.Element, ET.Element] = {}
        self.expanded_names: dict[ET.Element, str] = {}
        self._declarations: dict[str, str] = {}
        self.contents: list[XMLContent] = []
        self._parent: ET.Element | None = None
        self._owner: ET.Element | None = None
        self._tail = False
        self._slot: XMLContent | None = None
        self._pending: XMLContent | None = None

    def finish_data(self, *_args: str) -> None:
        """Close character data at the start of markup, including CDATA delimiters."""
        if self._pending is not None:
            self._pending.end = self.position()
            self._pending = None

    def start(self, tag: str, attrs: dict[str, str]) -> ET.Element:
        self.finish_data()
        qualified, expanded = _element_names(tag)
        attrs = {_element_names(name)[0]: value for name, value in attrs.items()}
        node = super().start(qualified, self._declarations | attrs)
        self._declarations.clear()
        if qualified != expanded:
            self.expanded_names[node] = expanded
        if self._parent is not None:
            self.parents[node] = self._parent
        self._parent = node
        self._owner, self._tail, self._slot = node, False, None
        return node

    def end(self, tag: str) -> ET.Element:
        self.finish_data()
        node = super().end(_element_names(tag)[0])
        self._parent = self.parents.get(node)
        self._owner, self._tail, self._slot = node, True, None
        return node

    def start_ns(self, prefix: str | None, uri: str | None) -> None:
        self._declarations[f"xmlns:{prefix}" if prefix else "xmlns"] = uri or ""

    def data(self, data: str) -> None:
        super().data(data)
        if self._owner is not None:
            if self._slot is None:
                start = self.position()
                self._slot = XMLContent(self._owner, self._tail, start, start)
                self.contents.append(self._slot)
            self._pending = self._slot


@dataclass(slots=True)
class XMLDocument:
    root: ET.Element
    parents: dict[ET.Element, ET.Element]
    expanded_names: dict[ET.Element, str]
    contents: list[XMLContent]

    def path(self, entry: XMLContent) -> str:
        """Format the existing user-facing tag path."""
        node = entry.element
        parts = [self.expanded_names.get(node, node.tag)]
        while node in self.parents:
            node = self.parents[node]
            parts.append(self.expanded_names.get(node, node.tag))
        return "/".join(reversed(parts)) + ("[tail]" if entry.is_tail else "")

    def fragment(self, selected: list[XMLContent]) -> str:
        """Project just the selected fields and their actual ancestors, in order."""
        if len(selected) == len(self.contents):
            return ET.tostring(self.root, encoding="unicode")

        def shell(original: ET.Element) -> ET.Element:
            copy = ET.Element(original.tag, original.attrib)
            # Whitespace-only fields separate siblings but are not chunking units.
            if original.text and original.text.isspace():
                copy.text = original.text
            if original.tail and original.tail.isspace():
                copy.tail = original.tail
            return copy

        root_copy = shell(self.root)
        copies = {self.root: root_copy}
        for entry in selected:
            node = entry.element
            ancestors = []
            while node not in copies:
                ancestors.append(node)
                node = self.parents[node]
            parent = copies[node]
            for original in reversed(ancestors):
                child = shell(original)
                parent.append(child)
                copies[original] = child
                parent = child
            if entry.is_tail:
                parent.tail = entry.text
            else:
                parent.text = entry.text
        return ET.tostring(root_copy, encoding="unicode")


def read_xml_source(source: str) -> XMLDocument:
    """Build the element tree and character spans with the same hardened parser."""
    from defusedxml.ElementTree import DefusedXMLParser

    builder = _SourceTreeBuilder()
    parser = DefusedXMLParser(target=builder)
    events = parser.parser
    # Keep original prefixes and local declarations, including bindings used only in values.
    events.namespace_prefixes = True
    events.ordered_attributes = False
    events.StartElementHandler, events.EndElementHandler = builder.start, builder.end
    events.StartNamespaceDeclHandler = builder.start_ns
    # Unbuffered character callbacks begin at the source token (also for entities).
    events.buffer_text = False
    line_ends = (match.end() for match in re.finditer(r"\r\n?|\n", source))
    line, line_start = 1, 0

    def position() -> int:
        nonlocal line, line_start
        while line < events.CurrentLineNumber:
            line_start = next(line_ends)
            line += 1
        return line_start + int(events.CurrentColumnNumber)

    builder.position = position
    events.StartCdataSectionHandler = events.EndCdataSectionHandler = builder.finish_data
    events.CommentHandler = events.ProcessingInstructionHandler = builder.finish_data
    try:
        parser.feed(source)
        root = parser.close()
    finally:
        # The Expat callbacks own the builder. Release its cursor reference on errors too.
        del builder.position
    return XMLDocument(
        root, builder.parents, builder.expanded_names, [entry for entry in builder.contents if entry.text.strip()]
    )


def xml_windows(contents: list[XMLContent], max_size: int, overlap: int) -> Iterator[list[XMLContent]]:
    """Group complete text fields by word count, retaining overlap in field units."""
    window: list[XMLContent] = []
    words = 0
    for entry in contents:
        size = len(entry.text.split())
        if window and words + size > max_size:
            yield window
            window = window[-overlap:] if 0 < overlap < len(window) else []
            words = sum(len(item.text.split()) for item in window)
        window.append(entry)
        words += size
    if window:
        yield window
