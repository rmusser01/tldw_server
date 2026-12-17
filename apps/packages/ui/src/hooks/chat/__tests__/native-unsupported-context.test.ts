import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const srcRoot = path.resolve(__dirname, "../../..")

/** Every `unsupportedContext: Boolean(...)` expression in a file, with its parentheses balanced. */
const unsupportedContextBlocks = (file: string): string[] => {
  const source = fs.readFileSync(path.resolve(srcRoot, file), "utf8")
  const blocks: string[] = []
  let from = 0
  for (;;) {
    const start = source.indexOf("unsupportedContext: Boolean(", from)
    if (start < 0) return blocks
    let depth = 0
    let end = source.indexOf("(", start)
    for (; end < source.length; end++) {
      if (source[end] === "(") depth++
      else if (source[end] === ")" && --depth === 0) break
    }
    blocks.push(source.slice(start, end + 1))
    from = end
  }
}

describe("what a character chat can't send", () => {
  it("ignores the formatting guide when deciding what a character chat can't send", () => {
    const blocks = [
      ...unsupportedContextBlocks("hooks/chat/useChatActions.ts"),
      ...unsupportedContextBlocks("components/Option/Playground/PlaygroundForm.tsx")
    ]
    expect(blocks.length).toBeGreaterThanOrEqual(4)
    for (const block of blocks) {
      expect(block).not.toMatch(/systemPromptAppendix|FormattingGuide/)
    }
  })

  it("leaves the formatting guide out of the character greeting's refusals", () => {
    const form = fs.readFileSync(path.resolve(srcRoot, "components/Option/Playground/PlaygroundForm.tsx"), "utf8")
    expect(form).not.toMatch(/resolveOutputFormattingGuideSuffix/)
  })

  it("still refuses web search in a character chat", () => {
    const blocks = unsupportedContextBlocks("hooks/chat/useChatActions.ts").filter((block) => block.includes("servicePromptChatModeParams"))
    expect(blocks).toHaveLength(2)
    for (const block of blocks) expect(block).toMatch(/servicePromptChatModeParams\.webSearch/)
  })
})
