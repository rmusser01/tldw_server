import React from "react"
import { PanelRightOpen } from "lucide-react"
import type { DynamicUIEnvelope, DynamicUISurface } from "@/types/dynamic-ui"
import { useArtifactsStore } from "@/store/artifacts"
import { DynamicUIErrorBoundary } from "./DynamicUIErrorBoundary"
import { DynamicUISourceFallback } from "./DynamicUISourceFallback"
import {
  isDynamicUIEnabledForSurface,
  loadDynamicUIRenderer,
  type DynamicUIRendererComponent
} from "./registry"

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

export const DynamicMessageRenderer = ({
  envelope,
  sourceMessageId,
  surface,
  onAction
}: {
  envelope: DynamicUIEnvelope
  sourceMessageId: string
  sourceText: string
  surface: DynamicUISurface
  onAction?: (payload: unknown) => void
}) => {
  const [Renderer, setRenderer] =
    React.useState<DynamicUIRendererComponent | null>(null)
  const [error, setError] = React.useState<string | null>(null)

  const handleAction = React.useCallback(
    (payload: unknown) => {
      if (!onAction) return
      const actionPayload = isRecord(payload) ? payload : { values: payload }
      onAction({
        ...actionPayload,
        renderer: envelope.renderer,
        sourceMessageId
      })
    },
    [envelope.renderer, onAction, sourceMessageId]
  )

  React.useEffect(() => {
    let active = true
    setError(null)
    setRenderer(null)

    if (!isDynamicUIEnabledForSurface(surface)) {
      return () => {
        active = false
      }
    }

    loadDynamicUIRenderer(envelope.renderer)
      .then((module) => {
        if (active) setRenderer(() => module.default)
      })
      .catch((err) => {
        if (!active) return
        setError(
          err instanceof Error ? err.message : "Failed to load renderer."
        )
      })

    return () => {
      active = false
    }
  }, [envelope.renderer, surface])

  const fallbackSource = envelope.source

  if (!isDynamicUIEnabledForSurface(surface)) {
    return <DynamicUISourceFallback source={fallbackSource} surface={surface} />
  }
  if (error) {
    return (
      <DynamicUISourceFallback
        source={fallbackSource}
        error={error}
        surface={surface}
      />
    )
  }
  if (!Renderer) {
    return <DynamicUISourceFallback source={fallbackSource} surface={surface} />
  }

  return (
    <div className="space-y-1.5">
      {surface === "web-chat" ? (
        <div className="flex justify-end">
          <button
            type="button"
            data-testid="openui-open-in-canvas"
            onClick={() =>
              useArtifactsStore.getState().openArtifact({
                id: `openui-${sourceMessageId}`,
                title: `OpenUI (${envelope.renderer})`,
                content: envelope.source,
                language: "json",
                kind: "openui"
              })
            }
            className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border bg-surface2 px-2 py-0.5 text-control [@media(pointer:coarse)]:min-h-11 font-medium text-text-muted hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <PanelRightOpen className="h-3 w-3" aria-hidden="true" />
            <span>Open in Canvas</span>
          </button>
        </div>
      ) : null}
      <DynamicUIErrorBoundary source={fallbackSource} surface={surface}>
        <Renderer
          envelope={envelope}
          sourceMessageId={sourceMessageId}
          source={envelope.source}
          onAction={handleAction}
        />
      </DynamicUIErrorBoundary>
    </div>
  )
}
