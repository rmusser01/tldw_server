import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"
import React from "react"

import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import { connectionAuthoritiesMatch } from "@/services/chat-surface-scope"

type NotesGraphAuthorityConfig = Pick<
  TldwConfig,
  "serverUrl" | "authMode" | "authSource" | "orgId" | "apiKey" | "accessToken"
>

type NotesGraphAuthorityResolution = {
  boundaryKey: string
  scope: string
}

const normalizeServerOrigin = (serverUrl: string): string | null => {
  try {
    return new URL(serverUrl.trim()).origin
  } catch {
    return null
  }
}

const buildBoundaryKey = (
  config: NotesGraphAuthorityConfig | null
): { key: string; origin: string; isCookieSession: boolean } | null => {
  if (!config) return null
  const origin = normalizeServerOrigin(config.serverUrl)
  if (!origin) return null
  const credential =
    config.authMode === "single-user" ? config.apiKey : config.accessToken
  const credentialBoundary = credential
    ? bytesToHex(
        sha256(
          utf8ToBytes(
            `tldw:notes-graph-config-boundary:v1\0${credential.trim()}`
          )
        )
      )
    : "none"
  return {
    key: JSON.stringify([
      origin,
      String(config.authMode || "unknown"),
      config.authSource ?? "manual",
      config.orgId ?? null,
      credentialBoundary
    ]),
    origin,
    isCookieSession: config.authSource === "cookie-session"
  }
}

export const createNotesGraphAuthorityScope = (
  serverOrigin: string,
  principalId: string | number
): string => {
  const tuple = JSON.stringify([
    normalizeServerOrigin(serverOrigin) ?? serverOrigin.trim(),
    String(principalId).trim()
  ])
  const digest = sha256(utf8ToBytes(`tldw:notes-graph-authority:v1\0${tuple}`))
  return `notes-graph:sha256:${bytesToHex(digest)}`
}

export const useNotesGraphAuthorityScope = ({
  config,
  loading,
  preserveScopeOnCookieResume = false
}: {
  config: NotesGraphAuthorityConfig | null
  loading: boolean
  preserveScopeOnCookieResume?: boolean
}): string | null => {
  // Keep the verified owner during a same-principal token refresh.
  const authorityConfigRef = React.useRef<NotesGraphAuthorityConfig | null>(null)
  if (!connectionAuthoritiesMatch(config, authorityConfigRef.current)) {
    authorityConfigRef.current = config ? { ...config } : null
  }
  const authorityConfig = authorityConfigRef.current
  const boundary = React.useMemo(() => buildBoundaryKey(authorityConfig), [authorityConfig])
  const boundaryKey = boundary?.key ?? null
  const boundaryOrigin = boundary?.origin ?? null
  const [resolution, setResolution] =
    React.useState<NotesGraphAuthorityResolution | null>(null)
  const hasVerifiedAuthority = resolution?.boundaryKey === boundaryKey
  const [revision, setRevision] = React.useState(0)
  const epochRef = React.useRef(0)
  const verificationFailedRef = React.useRef(false)
  const recoveryConfigRef = React.useRef(config)

  React.useEffect(() => {
    const previous = recoveryConfigRef.current
    recoveryConfigRef.current = config
    if (!loading && !hasVerifiedAuthority && verificationFailedRef.current && previous && config &&
      connectionAuthoritiesMatch(config, previous) &&
      config.accessToken !== previous.accessToken) {
      verificationFailedRef.current = false
      setRevision((current) => current + 1)
    }
  }, [config, hasVerifiedAuthority, loading])

  const verifyAuthority = React.useCallback((reuseRecentVerification: boolean) => {
    const epoch = ++epochRef.current
    verificationFailedRef.current = false
    if (loading || !boundaryKey || !boundaryOrigin) return

    void tldwAuth
      .getCurrentUser({ reuseRecentVerification })
      .then((user) => {
        if (epoch !== epochRef.current) return
        const principalId = String(user?.id ?? "").trim()
        if (!principalId || user?.is_active !== true) {
          verificationFailedRef.current = true
          setResolution(null)
          return
        }
        setResolution({
          boundaryKey,
          scope: createNotesGraphAuthorityScope(boundaryOrigin, principalId)
        })
      })
      .catch(() => {
        if (epoch === epochRef.current) {
          verificationFailedRef.current = true
          setResolution(null)
        }
      })
  }, [boundaryKey, boundaryOrigin, loading])

  React.useEffect(() => {
    setResolution(null)
    // Only the initial check may reuse the verification from app bootstrap (XP-16).
    verifyAuthority(revision === 0)
    return () => {
      epochRef.current += 1
    }
  }, [verifyAuthority, revision])

  React.useEffect(() => {
    const invalidate = () => {
      verificationFailedRef.current = false
      epochRef.current += 1
      setResolution(null)
      setRevision((current) => current + 1)
    }
    const revalidateCookieSession = () => {
      if (!boundary?.isCookieSession) return
      // Notes can keep its rows and editor mounted while the server confirms ownership.
      if (preserveScopeOnCookieResume) verifyAuthority(false)
      else invalidate()
    }
    const revalidateVisibleCookieSession = () => {
      if (document.visibilityState === "visible") revalidateCookieSession()
    }
    const configChanged = (event: Event) => {
      const detail = (event as CustomEvent<{
        authorityChanged?: boolean
        refreshSessionInvalidated?: boolean
      }>).detail
      if (detail?.authorityChanged !== false || detail.refreshSessionInvalidated || !hasVerifiedAuthority) invalidate()
    }
    window.addEventListener("tldw:config-updated", configChanged)
    window.addEventListener("tldw:auth-principal-changed", invalidate)
    window.addEventListener("focus", revalidateCookieSession)
    window.addEventListener("pageshow", revalidateCookieSession)
    document.addEventListener(
      "visibilitychange",
      revalidateVisibleCookieSession
    )
    return () => {
      window.removeEventListener("tldw:config-updated", configChanged)
      window.removeEventListener("tldw:auth-principal-changed", invalidate)
      window.removeEventListener("focus", revalidateCookieSession)
      window.removeEventListener("pageshow", revalidateCookieSession)
      document.removeEventListener(
        "visibilitychange",
        revalidateVisibleCookieSession
      )
    }
  }, [boundary?.isCookieSession, hasVerifiedAuthority, preserveScopeOnCookieResume, verifyAuthority])

  if (loading || !boundary || resolution?.boundaryKey !== boundary.key) {
    return null
  }
  return resolution.scope
}
