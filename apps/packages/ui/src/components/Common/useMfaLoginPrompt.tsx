import React, { useCallback, useEffect, useId, useRef, useState } from "react"
import { Input, Modal } from "antd"
import { useTranslation } from "react-i18next"
import type { PendingMfaLogin } from "@/services/tldw/TldwAuth"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

type Prompt = {
  challenge: PendingMfaLogin
  controller: AbortController
  resolve: (verified: boolean) => void
  verifying: boolean
  sessionSaved: boolean
}

/** Keep the password form's success path pending while its second factor is open. */
export function useMfaLoginPrompt() {
  const { t } = useTranslation("settings")
  const fieldId = useId()
  const mounted = useRef(false)
  const active = useRef<Prompt | null>(null)
  const [prompt, setPrompt] = useState<Prompt | null>(null)
  const [code, setCode] = useState("")
  const [error, setError] = useState("")
  const [verifying, setVerifying] = useState(false)

  const finish = useCallback((verified: boolean) => {
    const current = active.current
    if (!current) return
    active.current = null
    if (!verified) current.controller.abort()
    current.resolve(verified)
    if (mounted.current) {
      setPrompt(null)
      setCode("")
      setError("")
      setVerifying(false)
    }
  }, [])

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      // Publishing a verified session can remount the sign-in form itself.
      if (!active.current?.sessionSaved) finish(false)
    }
  }, [finish])

  useEffect(() => {
    if (!prompt) return
    return watchChatAccountChanges(changed => {
      // The service rechecks ownership during verification. Its own successful
      // credential publication is also an account change.
      if (changed && active.current === prompt && !prompt.verifying) finish(false)
    })
  }, [prompt, finish])

  const confirmMfa = useCallback((challenge: PendingMfaLogin): Promise<boolean> => {
    if (!mounted.current) return Promise.resolve(false)
    finish(false)
    return new Promise(resolve => {
      const current = { challenge, resolve, controller: new AbortController(), verifying: false, sessionSaved: false }
      active.current = current
      setPrompt(current)
    })
  }, [finish])

  const verify = async () => {
    const current = active.current
    if (!current || current.verifying || !code.trim()) return
    current.verifying = true
    setVerifying(true)
    setError("")
    try {
      await current.challenge.verify(code.trim(), current.controller.signal, () => { current.sessionSaved = true })
      if (active.current === current) finish(true)
    } catch (cause) {
      if (active.current !== current) return
      if (!mounted.current) {
        finish(false)
        return
      }
      const status = (cause as { status?: number } | null)?.status
      if (status === 401) setError(t("tldw.mfa.incorrect", "Incorrect code. Try another authenticator or backup code."))
      else if (status === 400 || status === 412) setError(t("tldw.mfa.expired", "This sign-in request has expired or changed. Cancel and sign in again."))
      else if (status === 0) setError(t("tldw.mfa.noAnswer", "The server did not answer in time. Cancel and sign in again."))
      else setError(t("tldw.mfa.failed", "Could not verify the code. Please try again."))
      current.verifying = false
      setVerifying(false)
      setCode("")
    }
  }

  const mfaPrompt = prompt && (
    <Modal open title={t("tldw.mfa.title", "Verify your sign-in")}
      okText={t("tldw.mfa.verify", "Verify code")} cancelText={t("common:cancel", "Cancel")}
      onOk={() => void verify()} onCancel={() => finish(false)}
      okButtonProps={{ disabled: !code.trim(), loading: verifying }}>
      <label htmlFor={fieldId}>{t("tldw.mfa.code", "Authenticator or backup code")}</label>
      <Input id={fieldId} autoFocus autoComplete="one-time-code" value={code}
        aria-invalid={Boolean(error)} aria-describedby={error ? fieldId + "-error" : undefined}
        onChange={event => setCode(event.target.value)} onPressEnter={() => void verify()} />
      {error && <p id={fieldId + "-error"} role="alert">{error}</p>}
    </Modal>
  )
  return { confirmMfa, mfaPrompt }
}
