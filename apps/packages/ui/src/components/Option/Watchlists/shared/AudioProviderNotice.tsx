import React from "react"
import { ExternalLink } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Alert } from "@/components/ui/primitives"
import { useTldwAudioStatus } from "@/hooks/useTldwAudioStatus"

interface AudioProviderNoticeProps {
  /** Open settings in a new tab so unsaved wizard/form state is never lost. */
  preserveContext?: boolean
  provider?: string
}

/**
 * Warns next to an audio option when the server says it cannot produce speech,
 * has zero configured voices, or when speech provider status could not be verified.
 */
export const AudioProviderNotice: React.FC<AudioProviderNoticeProps> = ({
  preserveContext = false,
  provider
}) => {
  const { t } = useTranslation(["watchlists"])
  const navigate = useNavigate()
  const { ttsHealthState, ttsHealthLoading, voicesAvailable, voicesLoading } =
    useTldwAudioStatus({ ttsProvider: provider, requireVoices: true })

  const isUnavailable = ttsHealthState === "unavailable" || ttsHealthState === "unhealthy"
  const hasNoVoices = !isUnavailable && voicesAvailable === false && !voicesLoading
  const isUnknown = !isUnavailable && !hasNoVoices && ttsHealthState === "unknown" && !ttsHealthLoading

  if (!isUnavailable && !hasNoVoices && !isUnknown) return null

  const actionLabel = t("watchlists:audioProvider.action", "Open speech settings")
  const variant = isUnknown ? "info" : "warning"
  const title = isUnavailable
    ? t("watchlists:audioProvider.title", "No speech provider is ready")
    : hasNoVoices
      ? t("watchlists:audioProvider.noVoicesTitle", "No speech voices available")
      : t("watchlists:audioProvider.unknownTitle", "Speech provider status could not be verified")
  const description = isUnavailable
    ? t(
        "watchlists:audioProvider.description",
        "Audio will fail until this server has a working speech provider. Written briefings are not affected."
      )
    : hasNoVoices
      ? t(
          "watchlists:audioProvider.noVoicesDescription",
          "The speech service is reachable, but no voices are configured for audio briefings. Written briefings are not affected."
        )
      : t(
          "watchlists:audioProvider.unknownDescription",
          "Audio briefings may fail if a speech provider is not configured on this server. Written briefings are not affected."
        )

  return (
    <Alert
      variant={variant}
      data-testid="watchlists-audio-provider-notice"
      title={title}
      action={
        preserveContext
          ? undefined
          : {
              label: actionLabel,
              onClick: () => navigate("/settings/speech")
            }
      }
    >
      <p className="m-0">{description}</p>
      {preserveContext && (
        <a
          href="#/settings/speech"
          target="_blank"
          rel="noreferrer"
          className="mt-2 inline-flex min-h-8 items-center gap-1 font-medium text-primary underline underline-offset-2"
        >
          {actionLabel}
          <ExternalLink className="h-3.5 w-3.5" aria-hidden />
        </a>
      )}
    </Alert>
  )
}
