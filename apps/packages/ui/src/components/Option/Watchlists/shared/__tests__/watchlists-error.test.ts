import { describe, expect, it } from "vitest"
import { mapWatchlistsError, toWatchlistsUndoError } from "../watchlists-error"

const t = (key: string, defaultValue?: string, options?: Record<string, unknown>) => {
  if (!defaultValue) return key
  return defaultValue.replace(/\{\{(\w+)\}\}/g, (_, token) => String(options?.[token] ?? ""))
}

it.each([
  [404, "Refresh the list and confirm the requested records still exist."],
  [410, "This Undo window ended. Refresh the list to see the latest changes."]
])("gives safe copy for a restore refused with HTTP %s", (status, copy) => {
  const error = Object.assign(new Error("Private restore details"), { status })
  expect(toWatchlistsUndoError(error, t, "feeds")).toMatchObject({ message: copy })
})

describe("mapWatchlistsError", () => {
  it("classifies network failures and includes retry guidance", () => {
    const mapped = mapWatchlistsError(new Error("Failed to fetch"), {
      t,
      context: "feeds",
      fallbackMessage: "Failed to load feeds"
    })

    expect(mapped.kind).toBe("network")
    expect(mapped.severity).toBe("error")
    expect(mapped.description).toContain("Check server connection")
  })

  it("classifies auth failures from status-bearing payloads", () => {
    const mapped = mapWatchlistsError(
      {
        status: 403,
        details: { detail: "forbidden" }
      },
      {
        t,
        context: "monitors",
        fallbackMessage: "Failed to load monitors"
      }
    )

    expect(mapped.kind).toBe("auth")
    expect(mapped.severity).toBe("warning")
    expect(mapped.description).toContain("Verify your login/API key permissions")
  })

  it("maps published_template_read_only 403 errors to Save as copy guidance", () => {
    const mapped = mapWatchlistsError(
      {
        status: 403,
        details: { detail: "published_template_read_only: built-in default cannot be edited" }
      },
      {
        t,
        context: "template"
      }
    )

    expect(mapped.status).toBe(403)
    expect(mapped.description).toContain("Save as copy")
  })

  it("extracts status from nested response payloads", () => {
    const mapped = mapWatchlistsError(
      {
        response: {
          status: 429,
          data: { detail: "too many requests" }
        }
      },
      {
        t,
        context: "activity"
      }
    )

    expect(mapped.status).toBe(429)
    expect(mapped.kind).toBe("rate_limit")
    expect(mapped.description).toContain("Reduce monitor frequency")
  })

  it("maps DNS lookup failures to host-resolution guidance", () => {
    const mapped = mapWatchlistsError(
      new Error("dnsResolutionError: Name resolution failed for feed host"),
      {
        t,
        context: "feed preflight",
        operationLabel: "test"
      }
    )

    expect(mapped.kind).toBe("dns")
    expect(mapped.description).toContain("source host resolves")
  })

  it("maps TLS failures to certificate guidance", () => {
    const mapped = mapWatchlistsError(
      new Error("TLS handshake failed: certificate verify failed"),
      {
        t,
        context: "run retry",
        operationLabel: "retry"
      }
    )

    expect(mapped.kind).toBe("tls")
    expect(mapped.description).toContain("TLS certificate settings")
  })

  it("maps validation failures to warning severity and remediation guidance", () => {
    const mapped = mapWatchlistsError(
      {
        status: 422,
        details: {
          detail: {
            code: "watchlists_validation_error",
            message: "Schedule is too frequent."
          }
        }
      },
      {
        t,
        context: "monitor setup",
        operationLabel: "save"
      }
    )

    expect(mapped.kind).toBe("validation")
    expect(mapped.severity).toBe("warning")
    expect(mapped.description).toContain("Review highlighted values")
  })

  it("maps gateway timeout statuses to timeout guidance", () => {
    const mapped = mapWatchlistsError(
      {
        response: {
          status: 504
        }
      },
      {
        t,
        context: "activity refresh"
      }
    )

    expect(mapped.kind).toBe("timeout")
    expect(mapped.description).toContain("Retry now")
  })
})
