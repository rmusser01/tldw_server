import { expect, it } from "vitest"
import { sharedStylesheetRules } from "./shared-stylesheet-rules"

it("connects the fenced-code font to the shared monospace setting", () => {
  const tokens = new Map(
    sharedStylesheetRules()
      .filter(({ selectors, media }) => selectors.includes(":root") && media.length === 0)
      .flatMap(({ declarations }) => declarations.map(({ prop, value }) => [prop, value] as const))
  )

  expect(tokens.get("--font-family-mono")).toMatch(/monospace/)
  expect(tokens.get("--font-mono")).toBe("var(--font-family-mono)")
})
