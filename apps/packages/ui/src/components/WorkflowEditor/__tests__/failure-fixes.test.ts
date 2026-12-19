import { describe, expect, it } from "vitest"
import { knownFailureFix } from "../failure-fixes"

const fix = { text: "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.", linkLabel: "Open provider keys", to: "/settings/provider-keys" }

describe("knownFailureFix", () => {
  it("names the fix for a rejected provider credential", () => {
    expect(knownFailureFix("The provider rejected the credential while listing its models.")).toEqual(fix)
  })
  it("names the fix for a missing API key", () => {
    expect(knownFailureFix(null, "OpenAI API key not configured")).toEqual(fix)
  })
  it("has no fix for other failures", () => {
    expect(knownFailureFix("Template error: x", null)).toBeNull()
    expect(knownFailureFix("SMTP credential rejected")).toBeNull()
  })
})
