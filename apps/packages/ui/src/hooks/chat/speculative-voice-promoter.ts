/**
 * Client-side rollout-gated speculative voice attempt promoter (M10 / ADR-138).
 *
 * Strictly gated behind ``voice_speculative_turn_v1`` (default 0% / off) AND
 * blocked whenever retrieval/RAG, citation grounding, or live executable tool
 * authority is active. Provisional text/audio stay completely off canonical
 * history and speakers until the single winning commit-matching attempt is
 * promoted; superseded or cancelled attempts retract with zero leakage.
 */

import {
  DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
  isFlagEnabledForRollout
} from "@/utils/feature-rollout"

export const SPECULATIVE_VOICE_FLAG_KEY = "voice_speculative_turn_v1" as const

export type SpeculativeEligibilityInput = {
  serverEnabled: boolean
  rolloutPercentage?: number
  subjectId: string
  ragEnabled?: boolean
  citationGroundingRequired?: boolean
  executableToolsEnabled?: boolean
  inertToolSchemasOnly?: boolean
}

export type SpeculativeAttemptRecord = {
  attemptId: string
  turnId: string
  hypothesisText: string
  state: "provisional" | "promoted" | "retracted"
  textChunks: string[]
  audioChunks: Uint8Array[]
}

export type SpeculativeCommitPromotion = {
  turnId: string
  promotedAttemptId: string | null
  retractedAttemptIds: string[]
  canonicalText: string | null
  canonicalAudioChunks: Uint8Array[]
}

const normalizeUtterance = (text: string): string =>
  text.trim().replace(/\s+/g, " ").toLowerCase()

export const isSpeculativeVoiceEligible = (
  input: SpeculativeEligibilityInput
): { allowed: boolean; reason: string | null } => {
  if (!input.serverEnabled) {
    return { allowed: false, reason: "server_disabled" }
  }
  const pct =
    input.rolloutPercentage ?? DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT
  const inCohort = isFlagEnabledForRollout({
    flagKey: SPECULATIVE_VOICE_FLAG_KEY,
    subjectId: input.subjectId,
    rolloutPercentage: pct
  })
  if (!inCohort) {
    return { allowed: false, reason: "rollout_disabled" }
  }
  if (input.ragEnabled || input.citationGroundingRequired) {
    return { allowed: false, reason: "retrieval_or_citation_authority_active" }
  }
  if (input.executableToolsEnabled && !input.inertToolSchemasOnly) {
    return { allowed: false, reason: "executable_tool_authority_active" }
  }
  return { allowed: true, reason: null }
}

export class SpeculativeVoiceAttemptPromoter {
  private readonly byTurn = new Map<string, SpeculativeAttemptRecord[]>()
  private readonly promotedTurns = new Map<string, string>()

  startAttempt(
    input: SpeculativeEligibilityInput & {
      turnId: string
      attemptId: string
      hypothesisText: string
    }
  ): { started: boolean; reason: string | null } {
    if (this.promotedTurns.has(input.turnId)) {
      return { started: false, reason: "turn_already_promoted" }
    }
    const eligibility = isSpeculativeVoiceEligible(input)
    if (!eligibility.allowed) {
      return { started: false, reason: eligibility.reason }
    }
    const list = this.byTurn.get(input.turnId) ?? []
    list.push({
      attemptId: input.attemptId,
      turnId: input.turnId,
      hypothesisText: input.hypothesisText,
      state: "provisional",
      textChunks: [],
      audioChunks: []
    })
    this.byTurn.set(input.turnId, list)
    return { started: true, reason: null }
  }

  bufferProvisionalOutput(
    turnId: string,
    attemptId: string,
    delta: { text?: string; audio?: Uint8Array }
  ): boolean {
    const attempt = (this.byTurn.get(turnId) ?? []).find(
      (item) => item.attemptId === attemptId && item.state === "provisional"
    )
    if (!attempt) return false
    if (delta.text) attempt.textChunks.push(delta.text)
    if (delta.audio) attempt.audioChunks.push(delta.audio)
    return true
  }

  commitTranscript(
    turnId: string,
    committedText: string
  ): SpeculativeCommitPromotion {
    const normCommitted = normalizeUtterance(committedText)
    const attempts = this.byTurn.get(turnId) ?? []
    let winner: SpeculativeAttemptRecord | null = null
    for (let i = attempts.length - 1; i >= 0; i -= 1) {
      const candidate = attempts[i]
      if (
        candidate.state === "provisional" &&
        normCommitted.length > 0 &&
        normalizeUtterance(candidate.hypothesisText) === normCommitted
      ) {
        winner = candidate
        break
      }
    }

    const retractedAttemptIds: string[] = []
    for (const attempt of attempts) {
      if (winner && attempt.attemptId === winner.attemptId) {
        attempt.state = "promoted"
      } else if (attempt.state !== "retracted") {
        attempt.state = "retracted"
        attempt.textChunks = []
        attempt.audioChunks = []
        retractedAttemptIds.push(attempt.attemptId)
      }
    }

    if (winner) {
      this.promotedTurns.set(turnId, winner.attemptId)
      return {
        turnId,
        promotedAttemptId: winner.attemptId,
        retractedAttemptIds,
        canonicalText: winner.textChunks.join(""),
        canonicalAudioChunks: [...winner.audioChunks]
      }
    }

    return {
      turnId,
      promotedAttemptId: null,
      retractedAttemptIds,
      canonicalText: null,
      canonicalAudioChunks: []
    }
  }

  cancelTurn(turnId: string): string[] {
    const retracted: string[] = []
    for (const attempt of this.byTurn.get(turnId) ?? []) {
      if (attempt.state === "provisional") {
        attempt.state = "retracted"
        attempt.textChunks = []
        attempt.audioChunks = []
        retracted.push(attempt.attemptId)
      }
    }
    return retracted
  }
}
