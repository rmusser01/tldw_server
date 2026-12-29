import { describe, expect, it } from "vitest"
import { getHeaderActionPolicy } from "../header-action-policy"

describe("getHeaderActionPolicy", () => {
  it.each(["", "?mode=agent&workspace=ws"])("enables chat session actions on the main chat route (%s)", (search) => {
    expect(getHeaderActionPolicy("/chat", search)).toMatchObject({
      showChatSessionActions: true,
      showChatTitle: true,
      showSessionModeBadge: true,
      showShareConversation: true,
    })
  })

  it("does not expose global chat actions in workspace chat mode", () => {
    expect(getHeaderActionPolicy("/chat", "?mode=workspace&workspace=ws")).toMatchObject({
      showChatSessionActions: false,
      showChatTitle: false,
      showSessionModeBadge: false,
      showShareConversation: false,
    })
  })

  it.each([
    "/knowledge",
    "/media",
    "/sources",
    "/settings",
    "/mcp-hub",
    "/stt",
    "/tts",
    "/quick-chat-popout",
  ])("hides chat session actions on %s", (pathname) => {
    expect(getHeaderActionPolicy(pathname)).toMatchObject({
      showChatSessionActions: false,
      showChatTitle: false,
      showSessionModeBadge: false,
      showShareConversation: false,
    })
  })

  it.each(["/chat/", "/chat//"])(
    "normalizes trailing slashes before classifying chat routes: %s",
    (pathname) => {
      expect(getHeaderActionPolicy(pathname)).toMatchObject({
        showChatSessionActions: true,
        showChatTitle: true,
        showSessionModeBadge: true,
        showShareConversation: true,
      })
    }
  )
})
