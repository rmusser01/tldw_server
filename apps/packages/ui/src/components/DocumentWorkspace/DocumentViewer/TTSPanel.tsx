import React, { useState } from "react"
import { useTranslation } from "react-i18next"
import { Button, Popover, Select, Slider, Tooltip, Spin, Progress } from "antd"
import {
  Volume2,
  Play,
  Pause,
  Square,
  Download,
  BookOpen
} from "lucide-react"
import type { UseDocumentTTSReturn } from "@/hooks/document-workspace/useDocumentTTS"
import { DocumentNarrationConsumer } from "./DocumentNarration"

interface TTSPanelProps {
  /** Text to speak when play is clicked without prior selection */
  defaultText?: string
  /** Dynamic extractor for reading the currently visible page or chapter */
  getDefaultText?: () => string | null
}

/**
 * TTS playback controls panel.
 *
 * Features:
 * - Play/Pause/Stop controls
 * - Read current page / chapter one-click action
 * - Voice selection
 * - Live speed & volume controls
 */
export const TTSPanel: React.FC<TTSPanelProps> = (props) => (
  <DocumentNarrationConsumer>
    {(player) => <PlaybackControls {...props} player={player} />}
  </DocumentNarrationConsumer>
)

const PlaybackControls = ({
  defaultText,
  getDefaultText,
  player
}: TTSPanelProps & { player: UseDocumentTTSReturn }) => {
  const { t } = useTranslation(["option", "common"])
  const [open, setOpen] = useState(false)
  const {
    state,
    voice,
    speed,
    volume,
    progress,
    audioUrl,
    voices,
    voicesLoading,
    speak,
    pause,
    resume,
    stop,
    setVoice,
    setSpeed,
    setVolume
  } = player

  const textToSpeak = defaultText || state.lastSpokenText
  const canPlay = !!(textToSpeak || state.currentText || getDefaultText)

  const handlePlayPause = () => {
    if (state.isPlaying) {
      pause()
    } else if (state.isPaused) {
      resume()
    } else if (textToSpeak) {
      void speak(textToSpeak)
    } else if (getDefaultText) {
      const visible = getDefaultText()
      if (visible) void speak(visible)
    }
  }

  const handleReadCurrentPage = () => {
    const visible = getDefaultText?.()
    if (visible) {
      void speak(visible)
    }
  }

  const speedMarks: Record<number, string> = {
    0.5: "0.5x",
    1: "1x",
    1.5: "1.5x",
    2: "2x"
  }

  const content = (
    <div className="w-64 space-y-4">
      {/* Playback controls */}
      <div className="flex items-center justify-center gap-2">
        <Tooltip title={state.isPlaying ? t("common:pause", "Pause") : t("common:play", "Play")}>
          <button
            type="button"
            onClick={handlePlayPause}
            aria-label={state.isPlaying ? t("common:pause", "Pause") : t("common:play", "Play")}
            disabled={state.isLoading || !canPlay}
            className="flex h-10 w-10 items-center justify-center rounded-full bg-primary text-primary-foreground hover:opacity-90 disabled:cursor-not-allowed disabled:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {state.isLoading ? (
              <Spin size="small" />
            ) : state.isPlaying ? (
              <Pause className="h-5 w-5" />
            ) : (
              <Play className="ml-0.5 h-5 w-5" />
            )}
          </button>
        </Tooltip>

        <Tooltip title={t("common:stop", "Stop")}>
          <button
            type="button"
            onClick={stop}
            aria-label={t("common:stop", "Stop")}
            disabled={!state.isLoading && !state.isPlaying && !state.isPaused}
            className="flex h-8 w-8 items-center justify-center rounded-full hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <Square className="h-4 w-4" />
          </button>
        </Tooltip>
      </div>

      {/* Read current page / chapter button */}
      {getDefaultText && (
        <Button
          size="small"
          block
          icon={<BookOpen className="h-3.5 w-3.5" />}
          onClick={handleReadCurrentPage}
          disabled={state.isLoading}
        >
          {t("option:documentWorkspace.readCurrentPage", "Read current page")}
        </Button>
      )}

      {/* Current text preview */}
      {state.currentText ? (
        <div className="line-clamp-2 rounded border border-border bg-surface2 p-2 text-xs text-text-muted">
          "{state.currentText}"
        </div>
      ) : !canPlay ? (
        <div className="rounded border border-border bg-surface2 p-2 text-center text-xs text-text-muted">
          {t("option:documentWorkspace.ttsSelectHint", "Select text in the document to listen")}
        </div>
      ) : state.lastSpokenText ? (
        <div className="line-clamp-2 rounded border border-border bg-surface2 p-2 text-xs text-text-muted">
          {t("option:documentWorkspace.ttsReplay", "Replay:")} "{state.lastSpokenText}"
        </div>
      ) : null}

      {/* Error message */}
      {state.error && (
        <div className="rounded border border-danger/30 bg-danger/10 p-2 text-xs text-danger">
          {state.error}
        </div>
      )}

      {/* Voice selection */}
      <div>
        <div className="mb-1.5 text-xs font-medium text-text-muted">
          {t("option:documentWorkspace.voice", "Voice")}
        </div>
        <Select
          aria-label={t("option:documentWorkspace.voice", "Voice")}
          value={voice}
          onChange={setVoice}
          loading={voicesLoading}
          className="w-full"
          size="small"
          options={voices.map((v) => ({
            value: v.id,
            label: (
              <span>
                {v.name}
                <span className="ml-1 text-xs text-text-muted">({v.provider})</span>
              </span>
            )
          }))}
          placeholder={t("option:documentWorkspace.selectVoice", "Select voice")}
        />
      </div>

      {/* Speed control */}
      <div>
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-xs font-medium text-text-muted">
            {t("option:documentWorkspace.speed", "Speed")}
          </span>
          <span className="text-xs text-text-muted">{speed}x</span>
        </div>
        <Slider
          min={0.5}
          max={2}
          step={0.1}
          value={speed}
          onChange={setSpeed}
          marks={speedMarks}
          tooltip={{ formatter: (v) => `${v}x` }}
        />
      </div>

      {/* Volume control */}
      <div>
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-xs font-medium text-text-muted">
            {t("option:documentWorkspace.volume", "Volume")}
          </span>
          <span className="text-xs text-text-muted">{Math.round(volume * 100)}%</span>
        </div>
        <Slider
          min={0}
          max={100}
          step={1}
          value={Math.round(volume * 100)}
          onChange={(v) => setVolume(v / 100)}
          tooltip={{ formatter: (v) => `${v}%` }}
        />
      </div>

      {/* Playback progress */}
      {(state.isPlaying || state.isPaused) && (
        <div>
          <Progress
            percent={Math.round(progress)}
            size="small"
            showInfo={false}
            strokeColor="var(--color-primary)"
          />
          <div className="mt-0.5 flex justify-between text-[10px] text-text-muted">
            <span>{Math.round(progress)}%</span>
          </div>
        </div>
      )}

      {/* Download audio */}
      {audioUrl && (
        <div className="flex justify-center">
          <a
            href={audioUrl}
            download="tts-audio.mp3"
            className="flex items-center gap-1 text-xs text-primary hover:underline"
          >
            <Download className="h-3 w-3" />
            {t("option:documentWorkspace.downloadAudio", "Download audio")}
          </a>
        </div>
      )}
    </div>
  )

  const isActive = state.isPlaying || state.isPaused || state.isLoading

  return (
    <Popover
      content={content}
      title={t("option:documentWorkspace.textToSpeechTitle", "Read Aloud")}
      trigger="click"
      placement="bottomRight"
      open={open}
      onOpenChange={setOpen}
    >
      <Tooltip title={t("option:documentWorkspace.textToSpeech", "Read aloud")}>
        <button
          type="button"
          aria-haspopup="dialog"
          aria-expanded={open}
          className={`flex min-h-11 min-w-11 items-center justify-center rounded p-1.5 hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus sm:min-h-8 sm:min-w-8 ${
            isActive ? "text-primary" : "text-text-muted hover:text-text"
          }`}
          aria-label={t("option:documentWorkspace.textToSpeech", "Read aloud")}
        >
          <Volume2 className="h-4 w-4" />
        </button>
      </Tooltip>
    </Popover>
  )
}

export default TTSPanel
