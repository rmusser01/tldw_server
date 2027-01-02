import { describe, expect, it } from "vitest"
import fixture from "./lighthouse.jsonl?raw"
import { inspectTranscript, makeTranscriptCopy } from "../sillytavern-transcript"
import { latestHistoryTipId } from "@/utils/history-selection"

const scene = fixture.trimEnd()
const now = new Date("2026-01-01T00:00:00Z")
const inspect = (text: string) => inspectTranscript(text, now)
const copy = (text = scene) => makeTranscriptCopy(inspect(text), "Lighthouse", 7, { provider: "local-llm", model: "local-test" })
const line = (fields: object) => JSON.stringify({ name: "Kit", is_user: true, mes: "A question?", ...fields })

describe("a SillyTavern transcript copy", () => {
  it("retains speaker roles, exact edited text and swipes; the selected reply is the native return tip", () => {
    const preview = inspect(scene)
    expect([preview.player, preview.character]).toEqual(["Kit", "Rowan"])
    expect(preview.warnings.join(" ")).toMatch(/authors_note/)
    expect(preview.warnings.join(" ")).toMatch(/Line 4.*image/)
    const body = copy()
    const rows = body.messages
    expect(rows.map(m => m.role)).toEqual(["assistant", "user", "assistant", "assistant"])
    expect(rows.map(m => m.content)).toEqual(["The beacon is dark.", "I lift the lamp.", "Nothing stirs.", "  A bell rings.\nTwice.  "])
    expect(rows[2].parent_message_id).toBe(rows[1].id)
    expect(rows[3].parent_message_id).toBe(rows[1].id)
    expect(latestHistoryTipId(rows.map(m => ({ id: m.id, parent_id: m.parent_message_id })))).toBe(rows[3].id)
    expect(rows[3].id > rows[2].id).toBe(true)
    expect(body.created_at).toBe("2024-06-09T10:00:00.000Z")
    expect(body.character_id).toBe(7)
    expect(body.roleplay_setup.player_name).toBe("Kit")
    expect(copy().id).not.toBe(body.id)
    expect(copy().messages[0].id).not.toBe(rows[0].id)
    const edited = copy(scene.replace('"mes":"  A bell rings.', '"mes":"  The bell rings.'))
    expect(edited.messages.at(-1)?.content).toBe("  The bell rings.\nTwice.  ")
    expect(edited.messages.map(m => m.content)).toContain("  A bell rings.\nTwice.  ")
  })

  it("explains omitted creative assets in the player’s terms", () => {
    const warnings = inspect(scene).warnings.join(" ")
    expect(warnings).toMatch(/author.s note.*chat_metadata\.authors_note/i)
    expect(warnings).toMatch(/attached image.*extra\.image/i)
  })

  it("attaches subsequent turns to the selected swipe and reports unreadable dates, branch data and hidden turns before import", () => {
    const preview = inspect(scene + "\n" + line({ send_date: "October 11, 2024 5:03pm", extra: { branches: ["other.jsonl"] } }) + "\n" + line({ is_system: true, mes: "Hidden thought." }))
    expect(preview.warnings.join(" ")).toMatch(/Line 5.*date/i)
    expect(preview.warnings.join(" ")).toMatch(/Line 5.*branches/i)
    expect(preview.warnings.join(" ")).toMatch(/Line 6.*(hidden|system)/i)
    const rows = makeTranscriptCopy(preview, "Copy", 8, { provider: "local-llm", model: "test" }).messages
    expect(rows.at(-1)?.parent_message_id).toBe(rows[3].id)
    expect(rows.at(-1)?.content).toBe("A question?")
  })

  it("reports a narrator, retains epoch milliseconds and explains rendered-text differences", () => {
    const turns = [
      line({ name: "Narrator", is_user: false, mes: "Fog settles.", extra: { type: "narrator" } }),
      line({ send_date: 1717927500123, mes: "Saved text", extra: { display_text: "Displayed text" } })
    ]
    const preview = inspect(scene + "\n" + turns.join("\n"))
    expect(preview.warnings.join(" ")).toMatch(/Line 5.*narrator/i)
    expect(preview.warnings.join(" ")).toMatch(/Line 6.*display.*saved/i)
    expect(preview.turns.at(-1)?.timestamp).toBe(new Date(1717927500123).toISOString())
    expect(preview.turns.at(-1)?.text).toBe("Saved text")
  })

  it("discloses omitted settings with false values and linked media in a swipe", () => {
    const preview = inspect(scene.replace('"authors_note":', '"floating_prompt_enabled":false,"authors_note":')
      .replace("Nothing stirs.", "![Harbor](https://example.invalid/harbor.jpg)"))
    expect(preview.warnings.join(" ")).toContain("chat_metadata.floating_prompt_enabled")
    expect(preview.warnings.join(" ")).toMatch(/Line 4.*media.*files/i)
    expect(preview.turns.at(-1)?.alternatives[0]).toContain("https://example.invalid/harbor.jpg")
  })

  it.each([
    [scene.replace('"Kit"', JSON.stringify("K\tit")), /player/i],
    [scene.replace('"Kit"', JSON.stringify("k".repeat(129))), /player/i],
    [scene + "\n" + line({ name: "Another player" }), /player/i],
    [scene + "\n" + line({ name: "Second character", is_user: false }), /character|group/i],
    [scene.replace('"chat_metadata":{', '"chat_metadata":{"group_id":2,'), /group/i],
    [scene.replace('"name":"Rowan"', '"original_avatar":"rowan.png","name":"Rowan"'), /group/i],
    [scene.replace('"is_user":true', '"is_user":"true"'), /speaker|is_user/i],
    [scene + "\n{bad", /Line 5/i],
    [line({ name: "Kit" }), /character/i],
    [scene.replace('"name":"Rowan"', '"name":"Kit"').replaceAll('"name":"Rowan"', '"name":"Kit"'), /speaker|distinct/i]
  ])("refuses ambiguous or incomplete transcripts", (text, error) => {
    expect(() => inspect(text as string)).toThrow(error as RegExp)
  })
})
