import { describe, expect, it } from "vitest"
import { markdownLineToPlainText, toChatMatchPreview, toChatTurnPreview, toPlainPreview, toSearchResultPreview } from "../plain-text-preview"

// NL-04 (#3101): list previews show one line of plain text, not raw Markdown.

it("previews assistant errors without interpreting user examples or exposing clipped records", () => {
  const encoded = "__tldw_error__:" + JSON.stringify({
    summary: "Chat failed.", hint: "Try again.", detail: "private_trace"
  })
  expect(toChatTurnPreview(encoded, "assistant")).toBe("Chat failed. Try again.")
  expect(toChatTurnPreview(encoded, "assistant", 10)).toBe(toPlainPreview("Chat failed. Try again.", { maxLength: 10 }))
  expect(toChatTurnPreview(encoded.slice(0, -3), "assistant")).toBe("")
  expect(toChatTurnPreview(encoded, "user")).toContain("private_trace")
})

describe("markdownLineToPlainText", () => {
  it("keeps adjacent code spans distinct and bounds work on long excerpts", () => {
    const row = "``a`b`` `c` and "
    expect(markdownLineToPlainText(row.repeat(100_000))).toBe("a`b c and ".repeat(250).trim())
  })

  it.each([
    ["List<T> and Map<Key, Value>", "List<T> and Map<Key, Value>"],
    ["Use List<String> here<br/>next", "Use List<String> here next"],
    ["Try `<b>**exact**</b>`", "Try <b>**exact**</b>"],
    ["# Heading", "Heading"],
    ["###   Deep heading ##", "Deep heading"],
    ["**Mood:** calm", "Mood: calm"],
    ["__bold__ and _italic_ and *star*", "bold and italic and star"],
    ["~~gone~~ kept", "gone kept"],
    ["Run `npm test` first", "Run npm test first"],
    ["Run ``a `tick` **bold**`` now", "Run a `tick` **bold** now"],
    ["Use `` `code` `` today", "Use `code` today"],
    ["See ```a ``b`` | c``` here", "See a ``b`` | c here"],
    ["Unclosed `` then `**literal**`", "Unclosed `` then **literal**"],
    ["\\`escaped\\` and ``C:\\_dir``", "`escaped` and C:\\_dir"],
    ["| ``x|`y```z`a`` | **ok** |", "x|`y```z`a · ok"],
    ["Glyph \ue045 \ue000 `\ue02a` **visible**", "Glyph \ue045 \ue000 \ue02a visible"],
    ["See [[Project Alpha]] for more", "See Project Alpha for more"],
    ["See [[Project Alpha|the project]]", "See the project"],
    ["Linked [[id:acd86f3a-492e-4a8b-90fb-ff282b9721fb]] note", "Linked note"],
    ["Read [the docs](https://example.test/docs)", "Read the docs"],
    ["![diagram](https://example.test/a.png) caption", "diagram caption"],
    ["> quoted text", "quoted text"],
    ["- [ ] open task", "open task"],
    ["* bullet", "bullet"],
    ["12. numbered", "numbered"],
    ["<div><p>Hello <b>world</b></p></div>", "Hello world"],
    ["**bold _and italic_ and `code`**", "bold and italic and code"],
    ["***both***", "both"],
    ["[x](https://en.wikipedia.org/wiki/Foo_(bar)) after", "x after"],
    ["\\*not italic\\* and 1\\_2", "*not italic* and 1_2"],
    ["| a | b |", "a · b"],
    ["> [!NOTE] Heads up", "Heads up"],
    ["snake_case_name stays", "snake_case_name stays"],
    ["2 * 3 * 4", "2 * 3 * 4"]
  ])("turns %j into %j", (line, expected) => {
    expect(markdownLineToPlainText(line)).toBe(expected)
  })
})

describe("toPlainPreview", () => {
  it("drops code fence lines and keeps the first meaningful line", () => {
    expect(toPlainPreview("```sql\nSELECT 1;\n```\nAfter")).toBe("SELECT 1;")
  })

  it.each([
    [["```c", "#include <stdio.h>", "```"], "#include <stdio.h>"],
    [["~~~md", "**literal**", "~~~"], "**literal**"],
    [["````md", "```", "````"], "```"],
    [["~~~", "```", "~~~"], "```"],
    [["~~~", "~~~ code", "~~~"], "~~~ code"],
    [["```", "    ```", "After the literal delimiter", "```"], "```"],
    [["~~~", "\t~~~", "After the literal delimiter", "~~~"], "~~~"],
    [["```python", 'print("a  b")', "```"], 'print("a  b")'],
    [["~~~", "   ~~~", "After the closing fence"], "After the closing fence"],
    [["~~~", "", "~~~~", "*After*"], "After"]
  ])("previews the first content line in %j", (lines, expected) => {
    expect(toPlainPreview(lines.join("\n"))).toBe(expected)
  })

  it("keeps a single-line code span literal without opening a fenced block", () => {
    const markdown = ["```**title**```", "# Details"].join("\n")
    expect(toPlainPreview(markdown)).toBe("**title**")
    expect(toPlainPreview(markdown, { skipLine: "title" })).toBe("Details")
  })

  it("does not treat backticks in an info string as a backtick fence", () => {
    expect(toPlainPreview("```example `span`\n**Next**")).toBe("Next")
    expect(toPlainPreview("~~~example `span`\n**Next**\n~~~")).toBe("**Next**")
  })

  it("clips literal code to the requested preview length", () => {
    expect(toPlainPreview("```c\n#include <stdio.h>\n```", { maxLength: 10 })).toBe(
      "#include <…"
    )
  })

  it("skips rules, blank lines and table separators", () => {
    expect(toPlainPreview("---\n\n| --- | --- |\n**Mood:** calm")).toBe("Mood: calm")
  })

  it("skips a line that repeats the title", () => {
    expect(toPlainPreview("# Research plan\n\nFocus on **coverage**.", { skipLine: "Research plan" })).toBe(
      "Focus on coverage."
    )
  })

  it.each(["#include <stdio.h>", "double  space"])(
    "skips a literal code line that repeats the title %j",
    (title) => {
      const markdown = ["```", title, "next code line", "```"].join("\n")
      expect(toPlainPreview(markdown, { skipLine: title })).toBe("next code line")
    }
  )

  it("returns nothing when the only line repeats the title", () => {
    expect(toPlainPreview("# Research plan", { skipLine: "# Research plan" })).toBe("")
  })

  it("collapses whitespace and truncates to one short line", () => {
    const preview = toPlainPreview(`Lots   of\tspace ${"word ".repeat(60)}`, { maxLength: 20 })
    expect(preview).toBe("Lots of space word w…")
  })

  it("cuts by character, never through an emoji's surrogate pair", () => {
    const preview = toPlainPreview("😀".repeat(200), { maxLength: 60 })
    expect(Array.from(preview)).toHaveLength(61)
    expect(preview.endsWith("😀…")).toBe(true)
    expect(preview).not.toMatch(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/)
  })

  it("skips YAML front matter", () => {
    expect(toPlainPreview("---\ntitle: Hello\ntags: [a]\n---\nBody")).toBe("Body")
  })

  it.each(["e\u0301", "👍🏽", "🇯🇵", "👨‍👩‍👧‍👦"])("keeps %s whole at a preview boundary", character => {
    expect(toPlainPreview("A" + character + "B", { maxLength: 2 })).toBe("A" + character + "…")
    expect(toChatTurnPreview(character, "assistant", 1)).toBe(character)
    expect(toSearchResultPreview("A\n" + character + "B", 3)).toBe("A " + character + "…")
  })

  it("bounds each content line independently after a heading or code fence", () => {
    expect(toPlainPreview("# Skip\na          🌍more", { skipLine: "Skip", maxLength: 3 })).toBe("a 🌍…")
    expect(toPlainPreview("~~~\n👩🏽‍💻!\n~~~", { maxLength: 1 })).toBe("👩🏽‍💻…")
    expect(markdownLineToPlainText("a".repeat(3999) + "👍🏽later")).toBe("a".repeat(3999) + "👍🏽")
  })

  it("skips a callout marker line and a setext underline", () => {
    expect(toPlainPreview("> [!NOTE]\n> text")).toBe("text")
    expect(toPlainPreview("Title\n=====\nBody", { skipLine: "Title" })).toBe("Body")
  })

  it("reads headings, dividers and tables inside the same blockquote", () => {
    const quote = "> # Report\n> ---\n> > Name | Command\n> > --- | ---\n> > Run | `a\\|b`\ncat | sort"
    expect(toPlainPreview(quote, { skipLine: "Report" })).toBe("Name · Command")
    expect(toChatTurnPreview(quote, "user")).toBe("Report Name · Command Run · a|b cat | sort")
    expect(toChatMatchPreview("> ### **Trip** details")).toBe("Trip details")
    expect(toPlainPreview("> cat | sort\n--- | ---")).toBe("cat | sort")
    expect(toPlainPreview("\\> # literal")).toBe("> # literal")
  })

  it("keeps quoted code literal until the fence or its containing quote ends", () => {
    const quote = "> > ~~~md\n> > > **literal**\n> > ~~~\n> **after**"
    expect(toPlainPreview(quote)).toBe("> **literal**")
    expect(toSearchResultPreview(quote, 140)).toBe("> **literal** after")
    expect(toChatTurnPreview("> ```js\n> a  **  b\n**outside**", "user")).toBe("a  **  b outside")
    expect(toPlainPreview("~~~\n> # literal\n~~~")).toBe("> # literal")
  })

  it("reads a table's first row as its cells", () => {
    expect(toPlainPreview("| a | b |\n|---|---|\n| 1 | 2 |")).toBe("a · b")
  })

  it("reads compact tables without outer pipes and stops at the next paragraph", () => {
    const table = "**Result** | Status\n:- | -:\nCount | [Ready](https://example.test)\n\ncat | sort"
    expect(toPlainPreview(table)).toBe("Result · Status")
    expect(toPlainPreview(table, { skipLine: "Result · Status" })).toBe("Count · Ready")
    expect(toSearchResultPreview(table, 140)).toBe("Result · Status Count · Ready (https://example.test) cat | sort")
  })

  it("unescapes table pipes inside code without consuming other backslashes", () => {
    const source = "Name | Command\n--- | ---\nRun | ``a `b` \\| C:\\tmp``"
    expect(toPlainPreview(source, { skipLine: "Name · Command" })).toBe("Run · a `b` | C:\\tmp")
    expect(toSearchResultPreview(source, 140)).toBe("Name · Command Run · a `b` | C:\\tmp")
    expect(toChatMatchPreview("| Run | `a\\|b` |")).toBe("Run · a|b")
    expect(toPlainPreview("`a\\|b`")).toBe("a\\|b")
    expect(toPlainPreview("~~~\n| `a\\|b` |\n~~~")).toBe("| `a\\|b` |")
  })

  it("keeps aliases, code and literal pipes within their cells", () => {
    expect(toPlainPreview("| [[Project|Plan]] | a\\|b | `x|y` |")).toBe("Plan · a|b · x|y")
    expect(toPlainPreview("cat | sort\nnot a table")).toBe("cat | sort")
    expect(toPlainPreview("~~~\ncat | sort\n-|-\n~~~")).toBe("cat | sort")
  })

  it("stays fast on a huge line with unclosed emphasis", () => {
    const started = performance.now()
    toPlainPreview("**a ".repeat(80000))
    toPlainPreview("_a ".repeat(40000))
    toPlainPreview("~~a ".repeat(40000))
    toPlainPreview("x".repeat(5_000_000))
    expect(performance.now() - started).toBeLessThan(500)
  })

  it("handles CRLF content", () => {
    expect(toPlainPreview("# Title\r\nBody line\r\n", { skipLine: "Title" })).toBe("Body line")
  })
})

describe("toChatMatchPreview", () => {
  it("keeps the server-selected excerpt through the match at the end", () => {
    const context = "context ".repeat(19)
    expect(toChatMatchPreview(`…${context}**term**…`)).toBe(`…${context}term…`)
  })

  it("keeps the matching table cell when separators widen the preview", () => {
    expect(toChatMatchPreview("|a|b|findme|")).toBe("a · b · findme")
  })

  it.each([
    ["| City | Days | | :--- | ---: | | **Oslo** | 3 | | Lima | 4 |", "City · Days · Oslo · 3 · Lima · 4"],
    ["…City | Days | |:-|-:| | Oslo | 3 |…", "…City · Days · Oslo · 3…"],
    ["…|:-|-:| | Oslo | 3 |", "…Oslo · 3"],
    ["| City | Days | |---|---|…", "City · Days…"],
    ["Trip: | City | Days | |---|---| | Oslo | 3 | next", "Trip: · City · Days · Oslo · 3 · next"],
    ["| Code | State | |---|---| | `a\\|b` | **ready** |", "Code · State · a|b · ready"],
    ["| Note | Value | |---|---| | --- | 3 |", "Note · Value · --- · 3"],
    ["Keep `| A | |---| | B |` literal", "Keep | A | |---| | B | literal"],
    ["left | right and cat | sort", "left | right and cat | sort"],
    ["```text | A | |---| | B | ```", "text | A | |---| | B |"]
  ])("formats a flattened table only outside literal code in %j", (source, expected) => {
    expect(toChatMatchPreview(source)).toBe(expected)
  })

  it("keeps the code in a flattened fenced excerpt", () => {
    expect(toChatMatchPreview("```python print(base ** power) ```")).toBe(
      "python print(base ** power)"
    )
  })

  it("preserves fenced code between formatted prose", () => {
    expect(toChatMatchPreview("**Example:** ```tsx const el = <LaunchButton /> ``` **Done.**")).toBe(
      "Example: tsx const el = <LaunchButton /> Done."
    )
  })

  it.each([
    ["**Example:** ```tsx const el = <LaunchButton />…", "Example: tsx const el = <LaunchButton />…"],
    ["…const el = <LaunchButton />…", "…const el = <LaunchButton />…"],
    ["Use `<LaunchButton />` in the form.", "Use <LaunchButton /> in the form."],
    ["Use `__init__` as the method.", "Use __init__ as the method."],
    ["Use ``a `tick` **bold**`` now", "Use a `tick` **bold** now"],
    ["Use `C:\\_temp` as the path.", "Use C:\\_temp as the path."],
    ["…base**launch**power ``` **Done**…", "…base**launch**power **Done**…"],
    [
      "…update **launch** in `app.yaml`: ```yaml service: web ``` **Done.**",
      "…update launch in app.yaml: yaml service: web Done."
    ],
    [
      "…update **launch** in `app.yaml`: ```yaml service: web…",
      "…update launch in app.yaml: yaml service: web…"
    ],
    [
      "…x = 1 ``` Now **run** `cmd`: ```python base**launch**power…",
      "…x = 1 Now run cmd: python base**launch**power…"
    ]
  ])("keeps literal code from %j", (source, preview) => {
    expect(toChatMatchPreview(source)).toBe(preview)
  })

  it("keeps a searchable destination alongside its link label", () => {
    expect(toChatMatchPreview("See [the docs](https://example.test/__init__).")).toBe(
      "See the docs (https://example.test/__init__)."
    )
  })

  it.each([null, "   ", "***", "```"])("omits the empty excerpt %j", (excerpt) => {
    expect(toChatMatchPreview(excerpt)).toBe("")
  })
})

describe("multiline search result previews", () => {
  it("keeps later matches and literal code while removing structure", () => {
    const source = [
      "# Heading", "", "- [x] **Orbital** mechanics", "```ts", "a ** b", "```", "Last"
    ].join("\n")
    expect(toPlainPreview(source)).toBe("Heading")
    expect(toSearchResultPreview(source, 300)).toBe("Heading Orbital mechanics a ** b Last")
  })

  it("clips the combined result on a character boundary", () => {
    expect(toPlainPreview("A\n**🌍** more", { maxLength: 3, multiline: true })).toBe("A 🌍…")
    expect(toPlainPreview("A\n**🌍**", { maxLength: 3, multiline: true })).toBe("A 🌍")
  })
})

it("never cuts a surrogate pair at the multiline scan boundary", () => {
  expect(toPlainPreview(" ".repeat(11) + "🌍more", { maxLength: 3, multiline: true })).toBe("🌍…")
})
