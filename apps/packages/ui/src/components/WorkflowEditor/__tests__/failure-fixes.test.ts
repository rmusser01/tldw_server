import { describe, expect, it } from "vitest"
import { knownFailureFix } from "../failure-fixes"

const fix = { text: "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.", linkLabel: "Open provider keys", to: "/settings/provider-keys" }

describe("knownFailureFix", () => {
  it("names the fix for the server's credential code", () => {
    expect(knownFailureFix({ reason_code_core: "provider_credential_error" })).toEqual(fix)
  })
  it("ignores message text without the code", () => {
    expect(knownFailureFix({ reason_code_core: "runtime_error", error_summary: "The provider rejected the credential while listing its models." })).toBeNull()
    expect(knownFailureFix({ reason_code_core: "runtime_error", error_summary: "Webhook API key invalid" })).toBeNull()
  })
  it("has no fix without a failure", () => {
    expect(knownFailureFix(null)).toBeNull()
  })
})
