import { afterEach, expect, it } from "vitest"
import { applyThemeTokens, clearThemeTokens } from "../apply-theme"
import { getBuiltinPresets, getDefaultTheme } from "../presets"
import { sharedStylesheetRules } from "./shared-stylesheet-rules"
import { buildChatTextClass } from "@/utils/chat-style"

afterEach(clearThemeTokens)

it("uses the same message size before and after applying each built-in theme", () => {
  const tokens = sharedStylesheetRules()
    .filter(rule => rule.selectors.includes(":root") && !rule.media.length)
    .flatMap(rule => rule.declarations.filter(decl => decl.prop === "--font-size-message"))
  expect(tokens.map(token => token.value)).toEqual(["16px"])
  for (const theme of getBuiltinPresets()) {
    applyThemeTokens(theme.palette.light, theme)
    expect(document.documentElement.style.getPropertyValue("--font-size-message"), theme.id).toBe("16px")
  }
})

it("keeps a saved custom message size even when it matches the previous default", () => {
  const theme = getDefaultTheme()
  applyThemeTokens(theme.palette.dark, {
    ...theme,
    builtin: false,
    typography: { ...theme.typography, fontSizeMessage: 15 }
  })
  expect(document.documentElement.style.getPropertyValue("--font-size-message")).toBe("15px")
})

it.each([
  ["sm", "text-body"],
  ["md", "text-message"],
  ["lg", "text-xl"],
  ["unknown", "text-message"]
])("keeps the selected font and color when applying size %s", (size, expected) => {
  expect(buildChatTextClass("blue", "mono", size))
    .toBe("text-blue-700 dark:text-blue-300 font-mono " + expected)
})
