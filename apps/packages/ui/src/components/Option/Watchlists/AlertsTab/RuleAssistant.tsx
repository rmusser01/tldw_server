import React, { useEffect, useRef, useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { getModelId, getModelProvider, isConfiguredUsableModel } from "@/hooks/playground/modelSelectorUtils"
import { useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import { tldwClient } from "@/services/tldw/TldwApiClient"

type Props = { onApply: (phrase: string) => void }

const prompt = [
  'Return only JSON in this shape: {"phrases":["literal substring"]}.',
  "Give one to three short alternative phrases likely to appear verbatim in an article about the question.",
  "Use the language of the question. Do not use regex, operators, instructions or explanations.",
  "If a literal substring would be misleading, return an empty list."
].join(" ")

function readPhrases(content: unknown): string[] {
  if (typeof content !== "string" || content.length > 4000) return []
  const data = JSON.parse(content.trim().replace(/^\x60{3}(?:json)?\s*|\s*\x60{3}$/gi, ""))
  if (!Array.isArray(data?.phrases)) return []
  const unique = new Set<string>()
  for (const phrase of data.phrases) {
    if (typeof phrase !== "string" || !phrase.trim() || phrase.length > 160 || /[\r\n]/.test(phrase)) continue
    unique.add(phrase.trim())
    if (unique.size === 3) break
  }
  return [...unique]
}

// A single Contains rule has no boolean operators or exclusions. Guard
// common requests before sending them, and explain this limit in every language.
const compoundQuestion = /\b(?:and|or|not|never|except|exclude|excludes|excluding|without|unless|but|neither|nor|omit|avoid)\b|(?:^|\s)[!-]\S|&&|\|\||\b\w+n['’]t\b/i

const field = "mt-1 block w-full rounded-md border border-border bg-surface px-3 py-2 text-text"

function Suggestions({ onApply }: Props) {
  const { t } = useTranslation("watchlists")
  const catalog = useChatModelCatalog()
  const [choice, setChoice] = useState("")
  const [question, setQuestion] = useState("")
  const [phrases, setPhrases] = useState<Array<{ id: number; text: string }>>([])
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])

  const models = new Map<string, { model: string; api_provider: string }>()
  for (const entry of catalog.data ?? []) {
    const model = getModelId(entry)
    const provider = getModelProvider(entry)
    if (isConfiguredUsableModel(entry) && provider !== "other" && model !== "auto") {
      models.set(`${provider}/${model}`, { model, api_provider: provider })
    }
  }
  const selected = models.get(choice)
  const unsupported = compoundQuestion.test(question)
  const reset = () => {
    setPhrases([])
    setFailed(false)
  }
  const send = async () => {
    if (!selected || !question.trim() || unsupported || pending.current) return
    const controller = new AbortController()
    pending.current = controller
    setBusy(true)
    reset()
    try {
      const response = await tldwClient.createChatCompletion({
        ...selected,
        stream: false,
        max_tokens: 240,
        messages: [
          { role: "system", content: prompt },
          { role: "user", content: question.trim() }
        ]
      }, { signal: controller.signal, timeoutMs: 45000 })
      const body = await response.json()
      if (controller.signal.aborted) return
      const results = readPhrases(body?.choices?.[0]?.message?.content)
      setPhrases(results.map((text, id) => ({ text, id })))
      setFailed(!results.length)
    } catch {
      if (!controller.signal.aborted) setFailed(true)
    } finally {
      pending.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  if (catalog.isFetching) return <p role="status">{t("assist.loading", "Checking configured models…")}</p>
  if (!models.size) return (
    <div role="status">
      {t("assist.unavailable", "No configured model available. Enter a phrase manually or check model settings.")}
      <Button onClick={() => void catalog.refetch()}>{t("assist.retry", "Retry")}</Button>
    </div>
  )
  return (
    <div className="mt-2 space-y-3 rounded-md border border-border p-3 text-sm">
      <p>{t("assist.privacy", "Send only the question below to the selected model. Its provider may be external and may charge for use. Leave private details out.")}</p>
      <label className="block">{t("assist.model", "Provider and model")}
        <select className={field} disabled={busy} value={choice} onChange={event => { reset(); setChoice(event.target.value) }}>
          <option value="">{t("assist.choose", "Choose a model")}</option>
          {Array.from(models.keys(), key => <option key={key} value={key}>{key}</option>)}
        </select>
      </label>
      <label className="block">{t("assist.question", "What do you want to follow?")}
        <textarea rows={2} maxLength={800} className={field} value={question} disabled={busy}
          onChange={event => { reset(); setQuestion(event.target.value) }} />
      </label>
      <div role="status">
        {unsupported
          ? t("assist.compound", "Suggestions can match only one phrase. For combined conditions or exclusions, enter a Regex rule manually and test it against recent updates.")
          : t("assist.literal", "Use one phrase. Only the words you apply will be checked.")}
      </div>
      <Button disabled={!selected || !question.trim() || unsupported || busy} loading={busy} onClick={() => void send()}>
        {t("assist.send", "Send question")}
      </Button>
      {failed && <p role="alert">{t("assist.failed", "No usable suggestion. Try a simpler question or type a phrase yourself.")}</p>}
      {!!phrases.length && <div role="status">{t("assist.review", "Choose one phrase to replace the pattern with Keyword and Contains. Exclusions, timing and combined conditions are unsupported. Test before saving.")}</div>}
      {phrases.map(({ id, text }) => (
        <div key={id} className="flex flex-wrap items-center gap-2">
          <input className={field + " min-w-0 flex-1 basis-52"} aria-label={t("assist.phrase", "Suggested phrase {{number}}", { number: id + 1 })}
            value={text} maxLength={160} onChange={event => {
              const next = event.target.value
              setPhrases(rows => rows.map(row => row.id === id ? { id, text: next } : row))
            }} />
          <Button disabled={!text.trim()} onClick={() => onApply(text.trim())}>{t("assist.use", "Use phrase")}</Button>
          <Button onClick={() => setPhrases(rows => rows.filter(row => row.id !== id))}>{t("assist.remove", "Remove")}</Button>
        </div>
      ))}
    </div>
  )
}

export function RuleAssistant({ onApply }: Props) {
  const { t } = useTranslation("watchlists")
  const [open, setOpen] = useState(false)
  return (
    <div className="mt-3">
      <Button aria-expanded={open} onClick={() => setOpen(current => !current)}>
        {open ? t("assist.close", "Close suggestions") : t("assist.open", "Suggest a phrase with AI")}
      </Button>
      {open && <Suggestions onApply={phrase => { setOpen(false); onApply(phrase) }} />}
    </div>
  )
}
