import { describe, expect, it } from "vitest"
import {
  RESEARCH_WORKSPACE_CAPABILITY_IDS,
  buildUnknownResearchWorkspaceCapabilities,
  comparisonsOffered,
  ledgerOffered,
  getArtifactCapabilityId,
  getCapability,
  isResearchWorkspaceCapabilitiesStale,
  normalizeResearchWorkspaceCapabilities
} from "../research-workspace-capabilities"
import type { ArtifactType } from "@/types/workspace"

describe("Research Workspace capabilities", () => {
  it("builds an unknown warning fallback for every capability", () => {
    const fallback = buildUnknownResearchWorkspaceCapabilities("network_error")

    expect(Object.keys(fallback.capabilities)).toEqual([
      ...RESEARCH_WORKSPACE_CAPABILITY_IDS
    ])
    for (const id of RESEARCH_WORKSPACE_CAPABILITY_IDS) {
      expect(fallback.capabilities[id]).toMatchObject({
        status: "unknown",
        mode: "warn",
        reason_code: "network_error"
      })
    }
  })

  it("normalizes malformed and partial payloads without trusting missing keys", () => {
    const normalized = normalizeResearchWorkspaceCapabilities({
      status: "ready",
      ttl_seconds: 60,
      capabilities: {
        chat: {
          status: "ready",
          mode: "allow",
          dependencies: ["llm"]
        },
        slides_generation: {
          status: "unavailable",
          mode: "block",
          dependencies: ["slides"],
          reason_code: "slides_unavailable"
        },
        junk: {
          status: "ready",
          mode: "allow",
          dependencies: []
        }
      },
      timestamp: "2026-05-13T00:00:00Z"
    })

    expect(normalized.status).toBe("ready")
    expect(normalized.ttl_seconds).toBe(60)
    expect(normalized.capabilities.chat.mode).toBe("allow")
    expect(normalized.capabilities.slides_generation.mode).toBe("block")
    expect(normalized.capabilities.source_browse.mode).toBe("warn")
    expect("junk" in normalized.capabilities).toBe(false)
  })

  it("treats invalid payloads as unknown warning payloads", () => {
    const normalized = normalizeResearchWorkspaceCapabilities({
      status: "banana",
      capabilities: {
        chat: { status: "ready", mode: "banana", dependencies: [] }
      }
    })

    expect(normalized.status).toBe("unknown")
    expect(normalized.capabilities.chat.mode).toBe("warn")
    expect(normalized.capabilities.chat.status).toBe("unknown")
  })

  it("detects stale payloads from ttl seconds and fetch time", () => {
    const payload = normalizeResearchWorkspaceCapabilities({
      status: "ready",
      ttl_seconds: 30,
      capabilities: {}
    })

    expect(isResearchWorkspaceCapabilitiesStale(payload, 1_000, 30_999)).toBe(false)
    expect(isResearchWorkspaceCapabilitiesStale(payload, 1_000, 31_001)).toBe(true)
  })

  it("maps artifact types to their capability boundary", () => {
    const textTypes: ArtifactType[] = [
      "summary",
      "mindmap",
      "report",
      "compare_sources",
      "flashcards",
      "quiz",
      "timeline",
      "data_table"
    ]

    for (const type of textTypes) {
      expect(getArtifactCapabilityId(type)).toBe("artifact_text_generation")
    }
    expect(getArtifactCapabilityId("slides")).toBe("slides_generation")
    expect(getArtifactCapabilityId("audio_overview")).toBe("audio_summary")
    expect(getArtifactCapabilityId("video_overview")).toBe("video_overview_generation")
    expect(getArtifactCapabilityId("infographic")).toBe("infographic_generation")
  })

  it("returns a capability by id without applying unrelated blocks", () => {
    const normalized = normalizeResearchWorkspaceCapabilities({
      status: "degraded",
      capabilities: {
        artifact_text_generation: {
          status: "ready",
          mode: "allow",
          dependencies: ["llm"]
        },
        slides_generation: {
          status: "unavailable",
          mode: "block",
          dependencies: ["slides"],
          reason_code: "slides_unavailable"
        }
      }
    })

    expect(getCapability(normalized, "artifact_text_generation").mode).toBe("allow")
    expect(getCapability(normalized, "slides_generation").mode).toBe("block")
  })

  it.each([
    ["the switch is off", { status: "unavailable", mode: "block", reason_code: "comparisons_disabled" }, false],
    ["the server does not report it", undefined, false],
    ["everything is ready", { status: "ready", mode: "allow", reason_code: null }, true],
    ["no model is available", { status: "unavailable", mode: "block", reason_code: "llm_unavailable" }, true],
    ["a health check was too slow", { status: "unknown", mode: "warn", reason_code: "llm_health_unknown" }, true]
  ])("offers comparisons by the switch alone: %s", (_when, capability, offered) => {
    const evidence_comparison = capability && { ...capability, dependencies: ["source_browse", "llm", "jobs_worker"] }
    const payload = normalizeResearchWorkspaceCapabilities({ status: "ready", capabilities: { evidence_comparison } })
    expect(comparisonsOffered(payload)).toBe(offered)
  })

  it.each([
    ["the server switched it off", { status: "unavailable", mode: "block", reason_code: "claim_ledger_disabled" }, false],
    ["an older server does not report it", undefined, true],
    ["it is on", { status: "ready", mode: "allow", reason_code: null }, true]
  ])("offers the claim ledger by its switch alone: %s", (_when, claim_ledger, offered) => {
    expect(ledgerOffered(normalizeResearchWorkspaceCapabilities({ status: "ready", capabilities: { claim_ledger } }))).toBe(offered)
    expect(ledgerOffered(undefined)).toBe(true)
  })
})
