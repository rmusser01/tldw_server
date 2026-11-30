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
 *  - until a logout, which forgets it.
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

let readGeneration: (() => number) | null = null
let verified: VerifiedPrincipal | null = null

/** Tie reuse to the host's stored-auth generation; null turns reuse off. */
export const bindVerifiedPrincipalGeneration = (
  read: (() => number) | null
): void => {
  readGeneration = read
  verified = null
}

/** The generation to remember a verification under, read before it starts. */
export const captureVerifiedPrincipalGeneration = (): number | null =>
  readGeneration ? readGeneration() : null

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
  generation: number,
  principal: object
): void => {
  verified = {
    key,
    generation,
    principal: { ...principal },
    expiresAt: Date.now() + VERIFIED_PRINCIPAL_REUSE_MS
  }
}

/** A copy of the principal verified for `key` in this generation, if fresh. */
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
  return current.key === key ? ({ ...current.principal } as T) : null
}

export const forgetVerifiedPrincipal = (): void => {
  verified = null
}
