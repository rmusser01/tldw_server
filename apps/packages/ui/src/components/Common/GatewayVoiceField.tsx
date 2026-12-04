import { useLayoutEffect, useRef, useState } from "react"
import { Button, Input, Select } from "antd"
import { useTranslation } from "react-i18next"

type Focusable = { focus: () => void }

type Props = {
  id: string
  label: string
  value: string
  options: { label: string; value: string }[]
  allowsManualVoice: boolean
  onChange: (value: string) => void
  loading?: boolean
  controlRef?: (control: Focusable | null) => void
}

/** Suggestions and manual entry share a value but never auto-select a suggestion. */
export function GatewayVoiceField({ id, label, value, options, allowsManualVoice, onChange, loading, controlRef }: Props) {
  const { t } = useTranslation("playground")
  const [mode, setMode] = useState<"manual" | "catalog" | null>(null)
  const control = useRef<Focusable | null>(null)
  const focusAfterToggle = useRef(false)
  const hasOptions = options.length > 0
  const manual = allowsManualVoice && (
    !hasOptions || mode === "manual" || (mode === null && value !== "" && !options.some((option) => option.value === value))
  )

  useLayoutEffect(() => {
    if (!focusAfterToggle.current) return
    focusAfterToggle.current = false
    control.current?.focus()
  }, [manual])

  const attachControl = (node: Focusable | null) => {
    control.current = node
    controlRef?.(node)
  }

  return (
    <div className="flex min-w-0 flex-col items-start gap-1">
      {manual ? (
        <Input
          ref={attachControl}
          id={id}
          aria-label={label}
          required
          spellCheck={false}
          value={value}
          placeholder={t("tts.voice.enterIdPlaceholder", "Enter the voice ID")}
          onChange={(event) => onChange(event.target.value)}
        />
      ) : (
        <Select
          ref={attachControl}
          id={id}
          aria-label={label}
          className="w-full focus-ring"
          value={value || undefined}
          options={options}
          loading={loading}
          disabled={!loading && !hasOptions}
          placeholder={t("tts.voice.selectVoice", "Select a voice")}
          onChange={onChange}
          showSearch
          optionFilterProp="label"
        />
      )}
      {allowsManualVoice && hasOptions && (
        <Button
          type="link"
          size="small"
          className="!px-0 focus-ring"
          aria-controls={id}
          onClick={() => {
            focusAfterToggle.current = true
            setMode(manual ? "catalog" : "manual")
          }}
        >
          {manual
            ? t("tts.voice.chooseListed", "Choose a listed voice")
            : t("tts.voice.enterId", "Enter a voice ID")}
        </Button>
      )}
    </div>
  )
}
