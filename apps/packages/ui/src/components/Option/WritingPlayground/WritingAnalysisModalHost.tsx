import React, { lazy, Suspense } from "react"
import { Spin } from "antd"
import { useTranslation } from "react-i18next"
import { useWritingPlaygroundStore } from "@/store/writing-playground"

const LazyStoryPulse = lazy(() => import("./modals/StoryPulseModal"))
const LazyPlotTracker = lazy(() => import("./modals/PlotTrackerModal"))
const LazyEventLine = lazy(() => import("./modals/EventLineModal"))
const LazyConnectionWeb = lazy(() => import("./modals/ConnectionWebModal"))

function PendingConnectionWeb() {
  const { t } = useTranslation("common")
  return <p role="status">{t("common:loading.content", "Loading content…")}</p>
}

export function WritingAnalysisModalHost() {
  const { analysisModalOpen, setAnalysisModalOpen } = useWritingPlaygroundStore()
  const onClose = () => setAnalysisModalOpen(null)

  return (
    <Suspense fallback={analysisModalOpen === "web" ? <PendingConnectionWeb /> : <Spin />}>
      {analysisModalOpen === "pulse" && <LazyStoryPulse open onClose={onClose} />}
      {analysisModalOpen === "plot" && <LazyPlotTracker open onClose={onClose} />}
      {analysisModalOpen === "timeline" && <LazyEventLine open onClose={onClose} />}
      {analysisModalOpen === "web" && <LazyConnectionWeb open onClose={onClose} />}
    </Suspense>
  )
}
