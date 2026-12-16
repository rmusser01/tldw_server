import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const readSource = (relativePath: string) =>
  fs.readFileSync(path.resolve(__dirname, relativePath), "utf8")

describe("chat width cross-surface guard", () => {
  it("keeps wider default chat content caps aligned across webui and extension surfaces", () => {
    const playgroundSource = readSource("../Playground.tsx")
    const playgroundChatSource = readSource("../PlaygroundChat.tsx")
    const playgroundCompareClusterSource = readSource("../PlaygroundCompareCluster.tsx")
    const playgroundFormSource = readSource("../PlaygroundForm.tsx")
    const messageSource = readSource("../../../Common/Playground/Message.tsx")
    const messageContentSource = readSource("../../../Common/Playground/MessageContent.tsx")
    const userMessageSource = readSource(
      "../../../Common/Playground/PlaygroundUserMessage.tsx"
    )
    const turnPresentationSource = readSource(
      "../../../Common/Playground/turn-presentation.ts"
    )
    const humanMessageSource = readSource("../../../Common/Playground/HumanMessge.tsx")
    const sidepanelFormSource = readSource("../../../Sidepanel/Chat/form.tsx")
    const sidepanelRouteSource = readSource("../../../../routes/sidepanel-chat.tsx")
    const extensionSidepanelRouteSource = readSource(
      "../../../../../../../tldw-frontend/extension/routes/sidepanel-chat.tsx"
    )

    const combinedMessageSource = messageSource + messageContentSource

    expect(playgroundSource).toContain("max-w-[64rem]")
    expect(playgroundChatSource).toContain("LazyPlaygroundCompareCluster")
    expect(playgroundCompareClusterSource).toContain(
      "w-full max-w-5xl md:px-4 mb-4 space-y-2"
    )
    expect(playgroundFormSource).toContain("max-w-[64rem]")
    expect(combinedMessageSource).toContain("max-w-5xl")
    const messageInsetMatches = combinedMessageSource.match(
      /max-w-\[calc\(100%-1\.75rem\)\]/g
    )
    expect(messageInsetMatches?.length ?? 0).toBeGreaterThanOrEqual(3)
    for (const source of [messageSource, messageContentSource]) {
      expect(source).toContain("MARKDOWN_BASE_CLASSES")
      expect(source).not.toMatch(/text-(?:body|message) .*\$\{assistantTextClass\}/)
    }
    expect(turnPresentationSource).toContain(
      '"prose break-words dark:prose-invert prose-p:leading-relaxed prose-pre:p-0 dark:prose-dark max-w-none"'
    )
    expect(combinedMessageSource).toContain(
      "prose max-w-none dark:prose-invert whitespace-pre-line"
    )
    expect(userMessageSource).toContain("max-w-5xl")
    expect(userMessageSource).toContain("rounded-3xl")
    expect(userMessageSource).toContain(
      "prose max-w-none dark:prose-invert break-words"
    )
    // The user bubble's width classes come from userBubbleWidthClass()
    // (turn-presentation.ts), so count the inset across both modules.
    expect(userMessageSource).toContain("max-w-[calc(100%-1.75rem)]")
    expect(userMessageSource).toContain("userBubbleWidthClass(")
    const userBubbleInsetMatches = (
      userMessageSource + turnPresentationSource
    ).match(/max-w-\[calc\(100%-1\.75rem\)\]/g)
    expect(userBubbleInsetMatches?.length ?? 0).toBeGreaterThanOrEqual(2)
    expect(humanMessageSource).toContain("max-w-none")
    expect(sidepanelFormSource).toContain("max-w-[64rem]")
    expect(sidepanelRouteSource).toContain("w-full max-w-5xl")
    expect(extensionSidepanelRouteSource.trim()).toBe('export { default } from "@/routes/sidepanel-chat"')
  })
})
