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
 * Warns next to an audio option when the server says it cannot produce speech.
 * An unknown state stays quiet: the sample test decides.
 */
export const AudioProviderNotice: React.FC<AudioProviderNoticeProps> = ({
  preserveContext = false,
  provider
}) => {
  const { t } = useTranslation(["watchlists"])
  const navigate = useNavigate()
  const { ttsHealthState } = useTldwAudioStatus({ ttsProvider: provider })
  if (ttsHealthState !== "unavailable" && ttsHealthState !== "unhealthy") return null

  const actionLabel = t("watchlists:audioProvider.action", "Open speech settings")

  return (
    <Alert
      variant="warning"
      data-testid="watchlists-audio-provider-notice"
      title={t("watchlists:audioProvider.title", "No speech provider is ready")}
      action={
        preserveContext
          ? undefined
          : {
              label: actionLabel,
              onClick: () => navigate("/settings/speech")
            }
      }
    >
      <p className="m-0">
        {t(
          "watchlists:audioProvider.description",
          "Audio will fail until this server has a working speech provider. Written briefings are not affected."
        )}
      </p>
      {preserveContext && (
        <a
          href="/settings/speech"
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
