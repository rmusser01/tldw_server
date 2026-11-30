import React from "react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Alert } from "@/components/ui/primitives"
import { useTldwAudioStatus } from "@/hooks/useTldwAudioStatus"

/**
 * Warns next to an audio option when the server says it cannot produce speech.
 * An unknown state stays quiet: the sample test decides.
 */
export const AudioProviderNotice: React.FC = () => {
  const { t } = useTranslation(["watchlists"])
  const navigate = useNavigate()
  const { ttsHealthState } = useTldwAudioStatus()
  if (ttsHealthState !== "unavailable" && ttsHealthState !== "unhealthy") return null

  return (
    <Alert
      variant="warning"
      data-testid="watchlists-audio-provider-notice"
      title={t("watchlists:audioProvider.title", "No speech provider is ready")}
      action={{
        label: t("watchlists:audioProvider.action", "Open speech settings"),
        onClick: () => navigate("/settings/speech")
      }}
    >
      {t(
        "watchlists:audioProvider.description",
        "Audio will fail until this server has a working speech provider. Written briefings are not affected."
      )}
    </Alert>
  )
}
