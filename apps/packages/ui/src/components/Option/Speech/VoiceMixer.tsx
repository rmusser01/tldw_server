// Mixer UI modelled on soundglade/kokoro-voice-mixer (MIT).
import React from "react"
import { useQueryClient } from "@tanstack/react-query"
import { Button, Input, Modal, Select, Slider, Typography, notification } from "antd"
import { useTranslation } from "react-i18next"
import { Shuffle, Star, Trash2, X } from "lucide-react"

import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { TldwTtsVoiceInfo } from "@/services/tldw/audio-providers"
import {
  DEFAULT_SPEED,
  MAX_MIX_VOICES,
  SPEED_MAX,
  SPEED_MIN,
  SPEED_STEP,
  formatRecipe,
  isMixVoiceId,
  makeBase,
  parseRecipe,
  percentages,
  randomMix,
  type MixVoice
} from "./voice-mix"

const { Text } = Typography

export const VOICE_LIST_QUERY_ROOTS = [
  "tldw-tts-providers",
  "tldw-tts-providers-picker",
  "fetchTldwTtsProviders",
  "tldw-voice-catalog",
  "fetchTldwVoices",
  "audio-voices"
]

const AUDIO_STUDIO_VOICE_KEYS = ["voices", "speech-providers"]

type Props = {
  model: string
  voices: TldwTtsVoiceInfo[]
  onUseVoice: (voiceId: string) => void
}

const voiceId = (v: TldwTtsVoiceInfo) => String(v.id ?? v.voice_id ?? "")
const voiceLabel = (v: TldwTtsVoiceInfo) => v.name || voiceId(v)

export function VoiceMixer({ model, voices, onUseVoice }: Props) {
  const { t } = useTranslation(["playground"])
  const queryClient = useQueryClient()

  const [name, setName] = React.useState("")
  const [mix, setMix] = React.useState<MixVoice[]>([])
  const [speed, setSpeed] = React.useState(DEFAULT_SPEED)
  const [editingId, setEditingId] = React.useState<string | null>(null)
  const [busy, setBusy] = React.useState(false)
  const [previewing, setPreviewing] = React.useState(false)
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null)

  const previewUrlRef = React.useRef<string | null>(null)
  React.useEffect(
    () => () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    },
    []
  )

  const baseVoices = voices.filter((v) => !isMixVoiceId(voiceId(v)))
  const mixEntries = voices.filter((v) => isMixVoiceId(voiceId(v)))
  const starters = mixEntries.filter((v) => v.starter)
  const mine = mixEntries.filter((v) => !v.starter)
  const labelFor = (id: string) => {
    const found = baseVoices.find((v) => voiceId(v) === id)
    return found ? voiceLabel(found) : id
  }
  const pcts = mix.length ? percentages(mix) : []

  const refreshVoiceLists = () =>
    queryClient.invalidateQueries({
      predicate: (q) => {
        const root = String(q.queryKey[0])
        if (VOICE_LIST_QUERY_ROOTS.includes(root)) return true
        return root === "audio-studio" && AUDIO_STUDIO_VOICE_KEYS.includes(String(q.queryKey[1]))
      }
    })

  const load = (entry: TldwTtsVoiceInfo, asNew: boolean) => {
    const parsed = parseRecipe(entry.recipe ?? "")
    setMix(parsed)
    setSpeed(entry.speed ?? DEFAULT_SPEED)
    setName(asNew ? "" : voiceLabel(entry))
    setEditingId(asNew ? null : voiceId(entry).slice(4))
  }

  const setWeight = (index: number, weight: number) =>
    setMix((prev) => prev.map((v, i) => (i === index ? { ...v, weight } : v)))

  const handleSurprise = () => {
    const result = randomMix(baseVoices.map(voiceId))
    setMix(result.voices)
    setSpeed(result.speed)
  }

  const handlePreview = async () => {
    if (!mix.length) return
    setPreviewing(true)
    try {
      const result = await tldwClient.synthesizeSpeechDetailed(
        t("playground:tts.mixer.previewText", "Hello, this is a preview of my custom voice mix."),
        { model, voice: formatRecipe(mix), speed, responseFormat: "mp3" }
      )
      const url = URL.createObjectURL(new Blob([result.buffer], { type: "audio/mpeg" }))
      if (previewUrlRef.current) {
        try {
          URL.revokeObjectURL(previewUrlRef.current)
        } catch {}
      }
      previewUrlRef.current = url
      setPreviewUrl(url)
    } catch {
      notification.error({
        message: t("playground:tts.mixer.previewFailed", "Preview failed"),
        description: t("playground:tts.mixer.previewFailedBody", "Unable to generate preview.")
      })
    } finally {
      setPreviewing(false)
    }
  }

  const handleSave = async (asNew: boolean) => {
    const trimmed = name.trim()
    if (!trimmed || !mix.length) return
    const config = { provider: "kokoro", voices: mix, speed }
    setBusy(true)
    try {
      if (editingId && !asNew) {
        await tldwClient.updateAudioPreset(editingId, { name: trimmed, config })
      } else {
        const created = await tldwClient.createAudioPreset({ kind: "voice_mix", name: trimmed, config })
        if (created?.id) setEditingId(created.id)
      }
      await refreshVoiceLists()
      notification.success({ message: t("playground:tts.mixer.saved", "Mix saved") })
    } catch {
      notification.error({
        message: t("playground:tts.mixer.saveFailed", "Could not save the mix"),
        description: t("playground:tts.mixer.saveFailedBody", "Check that the name is unique.")
      })
    } finally {
      setBusy(false)
    }
  }

  const handleDelete = (entry: TldwTtsVoiceInfo) => {
    const presetId = voiceId(entry).slice(4)
    Modal.confirm({
      title: t("playground:tts.mixer.deleteTitle", "Delete this mix?"),
      content: t(
        "playground:tts.mixer.deleteWarning",
        "The mix will keep working where it is already in use. Some screens, such as the TTS Playground, may switch to another voice the next time they open."
      ),
      okText: t("playground:tts.mixer.delete", "Delete"),
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await tldwClient.deleteAudioPreset(presetId)
        } catch {
          notification.error({
            message: t("playground:tts.mixer.deleteFailed", "Could not delete the mix")
          })
          return
        }
        if (editingId === presetId) {
          setEditingId(null)
          setName("")
          setMix([])
          setSpeed(DEFAULT_SPEED)
        }
        await refreshVoiceLists()
      }
    })
  }

  const renderEntry = (entry: TldwTtsVoiceInfo, starter: boolean) => {
    const label = voiceLabel(entry)
    return (
      <li key={voiceId(entry)} className="flex items-center justify-between gap-2">
        <span>{label}</span>
        <span className="flex gap-1">
          <Button
            size="small"
            aria-label={`${t("playground:tts.mixer.use", "Use")} ${label}`}
            onClick={() => onUseVoice(voiceId(entry))}
          >
            {t("playground:tts.mixer.use", "Use")}
          </Button>
          {starter ? (
            <Button
              size="small"
              aria-label={`${t("playground:tts.mixer.duplicate", "Duplicate")} ${label}`}
              onClick={() => load(entry, true)}
            >
              {t("playground:tts.mixer.duplicate", "Duplicate")}
            </Button>
          ) : (
            <>
              <Button
                size="small"
                aria-label={`${t("playground:tts.mixer.edit", "Edit")} ${label}`}
                onClick={() => load(entry, false)}
              >
                {t("playground:tts.mixer.edit", "Edit")}
              </Button>
              <Button
                size="small"
                danger
                aria-label={`${t("playground:tts.mixer.delete", "Delete")} ${label}`}
                icon={<Trash2 className="h-3 w-3" />}
                onClick={() => handleDelete(entry)}
              />
            </>
          )}
        </span>
      </li>
    )
  }

  const addable = baseVoices
    .filter((v) => !mix.some((m) => m.id === voiceId(v)))
    .map((v) => ({ value: voiceId(v), label: voiceLabel(v) }))

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <Input
          aria-label={t("playground:tts.mixer.name", "Mix name")}
          placeholder={t("playground:tts.mixer.namePlaceholder", "Name your mix")}
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        {mix.map((v, i) => (
          <div key={v.id} className="flex items-center gap-2">
            <span className="w-24 truncate">{labelFor(v.id)}</span>
            <Slider
              className="flex-1"
              min={1}
              max={100}
              value={v.weight}
              onChange={(value) => setWeight(i, value)}
              aria-label={`${t("playground:tts.mixer.share", "Share")} ${labelFor(v.id)}`}
              // rc-slider reads the handle label from this prop
              {...({ ariaLabelForHandle: `${t("playground:tts.mixer.share", "Share")} ${labelFor(v.id)}` } as object)}
            />
            <Text className="w-10 text-right">{pcts[i]}%</Text>
            <Button
              size="small"
              type="text"
              disabled={i === 0}
              aria-label={`${t("playground:tts.mixer.makeBase", "Make base voice")} ${labelFor(v.id)}`}
              icon={<Star className="h-3 w-3" />}
              onClick={() => setMix((prev) => makeBase(prev, i))}
            />
            <Button
              size="small"
              type="text"
              aria-label={`${t("playground:tts.mixer.remove", "Remove")} ${labelFor(v.id)}`}
              icon={<X className="h-3 w-3" />}
              onClick={() => setMix((prev) => prev.filter((_, j) => j !== i))}
            />
          </div>
        ))}
        <div className="flex items-center gap-2">
          <Select
            className="w-48"
            aria-label={t("playground:tts.mixer.addVoice", "Add voice")}
            placeholder={t("playground:tts.mixer.addVoice", "Add voice")}
            disabled={mix.length >= MAX_MIX_VOICES}
            value={null}
            options={addable}
            showSearch
            optionFilterProp="label"
            onChange={(id: string) => setMix((prev) => [...prev, { id, weight: 50 }])}
          />
          <Text type="secondary" className="text-xs">
            {mix.length}/{MAX_MIX_VOICES}
          </Text>
        </div>
        <div className="flex items-center gap-2">
          <Text>{t("playground:tts.mixer.speed", "Speed")}</Text>
          <Slider
            className="flex-1"
            min={SPEED_MIN}
            max={SPEED_MAX}
            step={SPEED_STEP}
            value={speed}
            onChange={setSpeed}
            {...({ ariaLabelForHandle: t("playground:tts.mixer.speed", "Speed") } as object)}
          />
          <Text className="w-10 text-right">{speed.toFixed(2)}</Text>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button icon={<Shuffle className="h-3 w-3" />} onClick={handleSurprise}>
            {t("playground:tts.mixer.surprise", "Surprise me")}
          </Button>
          <Button loading={previewing} disabled={!mix.length} onClick={handlePreview}>
            {t("playground:tts.mixer.preview", "Preview")}
          </Button>
          <Button
            type="primary"
            loading={busy}
            disabled={!name.trim() || !mix.length}
            onClick={() => handleSave(false)}
          >
            {t("playground:tts.mixer.save", "Save")}
          </Button>
          {editingId && (
            <Button disabled={!name.trim() || !mix.length || busy} onClick={() => handleSave(true)}>
              {t("playground:tts.mixer.saveAsNew", "Save as new")}
            </Button>
          )}
        </div>
        {previewUrl && <audio controls src={previewUrl} className="w-full" />}
      </div>

      <div>
        <Text strong>{t("playground:tts.mixer.starters", "Starter mixes")}</Text>
        <ul className="mt-1 flex flex-col gap-1">{starters.map((e) => renderEntry(e, true))}</ul>
      </div>
      <div>
        <Text strong>{t("playground:tts.mixer.mine", "My mixes")}</Text>
        <ul className="mt-1 flex flex-col gap-1">{mine.map((e) => renderEntry(e, false))}</ul>
      </div>
    </div>
  )
}
