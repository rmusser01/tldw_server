import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"

import { getRuntimeSingleUserApiKeyOverride } from "@/services/tldw/runtime-auth-override"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"

/**
 * The principal GET /api/v1/auth/me verified moments ago, for callers that
 * opt in to reusing it (owner decision 25, XP-16, #3101).
 *
 * The /notes graph-authority check ran auth/me again seconds after the app
 * bootstrap had verified the same token. A verification is now kept for a
 * short window and handed only to a caller that asks for it, and only:
 *  - for the same server, auth mode and source, organization and credential
 *    (the token or API key the request sends; cookie sessions have none, so
 *    they are never reused);
 *  - in the same stored-auth generation. The host binds that generation: the
 *    web app binds authStorage's, which advances on every signal that drops
 *    its stored-auth snapshot (#3435). Without a bound generation (the
 *    extension) nothing is reused;
 *  - until it is forgotten: by a logout, a tldw:auth-principal-changed
 *    event, or a later auth/me check that fails. A verification still in
 *    flight when it is forgotten is not kept either.
 *
 * A caller that must observe a rotation, such as the bootstrap's own
 * check that decides a sign-out, never opts in.
 */
export const VERIFIED_PRINCIPAL_REUSE_MS = 10_000

type CredentialConfig = Pick<
  TldwConfig,
  "serverUrl" | "authMode" | "authSource" | "orgId" | "apiKey" | "accessToken"
>

type VerifiedPrincipal = {
  key: string
  generation: number
  principal: object
  expiresAt: number
}

/** What a verification started under; read before its request is sent. */
export type PrincipalVerification = {
  generation: number
  forgetEpoch: number
}

let readGeneration: (() => number) | null = null
let verified: VerifiedPrincipal | null = null
// Advances on every forget, so a verification started before it is not kept.
let forgetEpoch = 0

let stopWatchingPrincipal: (() => void) | null = null

export const forgetVerifiedPrincipal = (): void => {
  forgetEpoch += 1
  verified = null
}

const watchPrincipalChanges = (): void => {
  if (stopWatchingPrincipal || typeof window === "undefined") return
  const forget = () => forgetVerifiedPrincipal()
  window.addEventListener("tldw:auth-principal-changed", forget)
  stopWatchingPrincipal = () =>
    window.removeEventListener("tldw:auth-principal-changed", forget)
}

/** Tie reuse to the host's stored-auth generation; null turns reuse off. */
export const bindVerifiedPrincipalGeneration = (
  read: (() => number) | null
): void => {
  readGeneration = read
  forgetVerifiedPrincipal()
  if (read) {
    watchPrincipalChanges()
  } else {
    stopWatchingPrincipal?.()
    stopWatchingPrincipal = null
  }
}

/** Start a verification; null when nothing it verifies can be kept. */
export const beginPrincipalVerification = (): PrincipalVerification | null =>
  readGeneration ? { generation: readGeneration(), forgetEpoch } : null

/** A credential-bound key, or null when the request has no credential. */
export const verifiedPrincipalKey = (
  config: CredentialConfig | null | undefined
): string | null => {
  if (!config || config.authSource === "cookie-session") return null
  // request-core sends a runtime API key ahead of the configured credential.
  const runtimeApiKey = String(getRuntimeSingleUserApiKeyOverride() || "").trim()
  const credential = runtimeApiKey
    ? ["key", runtimeApiKey]
    : config.authMode === "multi-user"
      ? ["bearer", String(config.accessToken || "").trim()]
      : ["key", String(config.apiKey || "").trim()]
  if (!credential[1]) return null
  const tuple = JSON.stringify([
    String(config.serverUrl || "").trim().replace(/\/+$/, ""),
    config.authMode || "single-user",
    config.authSource || "manual",
    config.orgId ?? null,
    credential
  ])
  return bytesToHex(sha256(utf8ToBytes(`tldw:verified-principal:v1\0${tuple}`)))
}

export const rememberVerifiedPrincipal = (
  key: string,
  verification: PrincipalVerification,
  principal: object
): void => {
  if (verification.forgetEpoch !== forgetEpoch) return
  // A verification from an older generation could never be reused, and
  // keeping it would replace a newer one that can.
  if (!readGeneration || readGeneration() !== verification.generation) return
  let copy: object
  try {
    copy = structuredClone(principal)
  } catch {
    // auth/me answers JSON; anything that cannot be copied is not kept.
    verified = null
    return
  }
  verified = {
    key,
    generation: verification.generation,
    principal: copy,
    expiresAt: Date.now() + VERIFIED_PRINCIPAL_REUSE_MS
  }
}

/**
 * A deep copy of the principal verified for `key` in this generation, if
 * fresh, so no caller can change the roles or permissions another is given.
 */
export const takeVerifiedPrincipal = <T extends object>(key: string): T | null => {
  const current = verified
  if (!current || !readGeneration) return null
  if (
    current.generation !== readGeneration() ||
    Date.now() >= current.expiresAt
  ) {
    verified = null
    return null
  }
  return current.key === key ? (structuredClone(current.principal) as T) : null
}

const hot = (
  import.meta as { hot?: { dispose: (callback: () => void) => void } }
).hot
hot?.dispose(() => {
  stopWatchingPrincipal?.()
  stopWatchingPrincipal = null
})
