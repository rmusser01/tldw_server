import { Button, Card, Input, Typography } from "antd"
import React from "react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives"

import {
  finalizeNormalizedOcclusionRect,
  formatNormalizedOcclusionRect,
  resolveNextSelectedOcclusionId,
  type NormalizedOcclusionRect
} from "../utils/image-occlusion"

const MIN_REGION_SIZE_PX = 8

export interface ImageOcclusionRegion extends NormalizedOcclusionRect {
  id: string
  label: string
}

interface ImageOcclusionPanelState {
  sourceFile: File | null
  sourceUrl: string | null
  regions: ImageOcclusionRegion[]
  selectedRegionId: string | null
}

interface ImageOcclusionPanelProps {
  onChange?: (state: ImageOcclusionPanelState) => void
  hideHelpText?: boolean
}

interface DragState {
  mode: "draw" | "move" | "resize"
  regionId?: string
  initialRegion?: ImageOcclusionRegion
  pointerId?: number
  startClientX: number
  startClientY: number
  currentClientX: number
  currentClientY: number
  bounds: {
    left: number
    top: number
    width: number
    height: number
  }
}

const { Text } = Typography
const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

export const ImageOcclusionPanel: React.FC<ImageOcclusionPanelProps> = ({
  onChange,
  hideHelpText = false
}) => {
  const { t } = useTranslation(["option", "common"])
  const [sourceFile, setSourceFile] = React.useState<File | null>(null)
  const [sourceUrl, setSourceUrl] = React.useState<string | null>(null)
  const [regions, setRegions] = React.useState<ImageOcclusionRegion[]>([])
  const [selectedRegionId, setSelectedRegionId] = React.useState<string | null>(null)
  const [dragState, setDragState] = React.useState<DragState | null>(null)
  const [isDragOver, setIsDragOver] = React.useState(false)
  const overlayRef = React.useRef<HTMLDivElement | null>(null)
  const nextRegionIdRef = React.useRef(1)

  React.useEffect(() => {
    onChange?.({
      sourceFile,
      sourceUrl,
      regions,
      selectedRegionId
    })
  }, [onChange, regions, selectedRegionId, sourceFile, sourceUrl])

  React.useEffect(() => {
    return () => {
      if (sourceUrl) {
        URL.revokeObjectURL(sourceUrl)
      }
    }
  }, [sourceUrl])

  const loadSourceImageFile = React.useCallback((nextFile: File) => {
    setSourceFile(nextFile)
    setRegions([])
    setSelectedRegionId(null)
    nextRegionIdRef.current = 1

    setSourceUrl((previous) => {
      if (previous) {
        URL.revokeObjectURL(previous)
      }
      return URL.createObjectURL(nextFile)
    })
  }, [])

  const handleSourceFileChange = React.useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const nextFile = event.target.files?.[0] ?? null
      event.target.value = ""
      if (!nextFile) return
      loadSourceImageFile(nextFile)
    },
    [loadSourceImageFile]
  )

  const handlePaste = React.useCallback(
    (event: React.ClipboardEvent<HTMLDivElement>) => {
      const items = event.clipboardData?.items
      if (!items) return
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile()
          if (file) {
            event.preventDefault()
            loadSourceImageFile(file)
            return
          }
        }
      }
    },
    [loadSourceImageFile]
  )

  const handlePointerDown = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    if (bounds.width <= 0 || bounds.height <= 0) {
      return
    }
    try {
      event.currentTarget.setPointerCapture?.(event.pointerId)
    } catch {
      // jsdom or synthetic events may not support pointer capture
    }
    setDragState({
      mode: "draw",
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      currentClientX: event.clientX,
      currentClientY: event.clientY,
      bounds: {
        left: bounds.left,
        top: bounds.top,
        width: bounds.width,
        height: bounds.height
      }
    })
  }, [])

  const handleRegionPointerDown = React.useCallback(
    (
      event: React.PointerEvent<HTMLElement>,
      region: ImageOcclusionRegion,
      mode: "move" | "resize"
    ) => {
      event.stopPropagation()
      setSelectedRegionId(region.id)
      const bounds = overlayRef.current?.getBoundingClientRect()
      if (!bounds || bounds.width <= 0 || bounds.height <= 0) return
      try {
        overlayRef.current?.setPointerCapture?.(event.pointerId)
      } catch {
        // synthetic event fallback
      }
      setDragState({
        mode,
        regionId: region.id,
        initialRegion: region,
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        currentClientX: event.clientX,
        currentClientY: event.clientY,
        bounds: {
          left: bounds.left,
          top: bounds.top,
          width: bounds.width,
          height: bounds.height
        }
      })
    },
    []
  )

  const handlePointerMove = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    setDragState((previous) => {
      if (!previous) return previous
      if (previous.mode === "move" && previous.regionId && previous.initialRegion) {
        const dx = (event.clientX - previous.startClientX) / previous.bounds.width
        const dy = (event.clientY - previous.startClientY) / previous.bounds.height
        const nextX = clamp01(Math.min(1 - previous.initialRegion.width, previous.initialRegion.x + dx))
        const nextY = clamp01(Math.min(1 - previous.initialRegion.height, previous.initialRegion.y + dy))
        setRegions((curr) =>
          curr.map((r) => (r.id === previous.regionId ? { ...r, x: nextX, y: nextY } : r))
        )
      } else if (previous.mode === "resize" && previous.regionId && previous.initialRegion) {
        const dx = (event.clientX - previous.startClientX) / previous.bounds.width
        const dy = (event.clientY - previous.startClientY) / previous.bounds.height
        const minW = Math.min(0.95, MIN_REGION_SIZE_PX / previous.bounds.width)
        const minH = Math.min(0.95, MIN_REGION_SIZE_PX / previous.bounds.height)
        const nextW = Math.max(minW, Math.min(1 - previous.initialRegion.x, previous.initialRegion.width + dx))
        const nextH = Math.max(minH, Math.min(1 - previous.initialRegion.y, previous.initialRegion.height + dy))
        setRegions((curr) =>
          curr.map((r) => (r.id === previous.regionId ? { ...r, width: nextW, height: nextH } : r))
        )
      }
      return {
        ...previous,
        currentClientX: event.clientX,
        currentClientY: event.clientY
      }
    })
  }, [])

  const handlePointerUp = React.useCallback(() => {
    setDragState((previous) => {
      if (!previous) {
        return previous
      }
      if (previous.mode !== "draw") {
        return null
      }

      const normalized = finalizeNormalizedOcclusionRect({
        startClientX: previous.startClientX,
        startClientY: previous.startClientY,
        endClientX: previous.currentClientX,
        endClientY: previous.currentClientY,
        bounds: previous.bounds,
        minSizePx: MIN_REGION_SIZE_PX
      })

      if (!normalized) {
        return null
      }

      const regionId = `region-${nextRegionIdRef.current++}`
      setRegions((current) => [
        ...current,
        {
          id: regionId,
          label: "",
          ...normalized
        }
      ])
      setSelectedRegionId(regionId)
      return null
    })
  }, [])

  const handlePointerCancel = React.useCallback(() => {
    setDragState(null)
  }, [])

  const handleLabelChange = React.useCallback((regionId: string, label: string) => {
    setRegions((current) =>
      current.map((region) => (region.id === regionId ? { ...region, label } : region))
    )
  }, [])

  const handleRemoveRegion = React.useCallback((regionId: string) => {
    setRegions((current) => {
      setSelectedRegionId((currentSelected) => {
        if (currentSelected !== regionId) {
          return currentSelected
        }
        return resolveNextSelectedOcclusionId(
          current.map((region) => region.id),
          regionId
        )
      })
      return current.filter((region) => region.id !== regionId)
    })
  }, [])

  const draftRect = React.useMemo(() => {
    if (!dragState || dragState.mode !== "draw") {
      return null
    }
    return finalizeNormalizedOcclusionRect({
      startClientX: dragState.startClientX,
      startClientY: dragState.startClientY,
      endClientX: dragState.currentClientX,
      endClientY: dragState.currentClientY,
      bounds: dragState.bounds,
      minSizePx: 0
    })
  }, [dragState])

  const selectedRegionLabel = React.useMemo(() => {
    const selectedIndex = regions.findIndex((region) => region.id === selectedRegionId)
    if (selectedIndex === -1) {
      return t("option:flashcards.occlusionNoRegionSelected", {
        defaultValue: "No region selected"
      })
    }
    return t("option:flashcards.occlusionSelectedRegion", {
      defaultValue: "Region {{index}}",
      index: selectedIndex + 1
    })
  }, [regions, selectedRegionId, t])

  const handleCanvasKeyDown = React.useCallback(
    (event: React.KeyboardEvent<HTMLDivElement>) => {
      if ((event.key === "Delete" || event.key === "Backspace") && selectedRegionId) {
        const target = event.target as HTMLElement | null
        if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return
        event.preventDefault()
        handleRemoveRegion(selectedRegionId)
      }
    },
    [handleRemoveRegion, selectedRegionId]
  )

  return (
    <div
      className="flex flex-col gap-3"
      onPaste={handlePaste}
      onKeyDown={handleCanvasKeyDown}
    >
      {!hideHelpText && (
        <Text type="secondary">
          {t("option:flashcards.occlusionHelp", {
            defaultValue:
              "Upload or paste an image, drag rectangular occlusions, label each region, then generate drafts."
          })}
        </Text>
      )}

      <div
        className={`rounded-lg border-2 border-dashed p-3 transition-colors ${
          isDragOver ? "border-primary bg-primary/5" : "border-border"
        }`}
        onDragOver={(event) => {
          event.preventDefault()
          setIsDragOver(true)
        }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={(event) => {
          event.preventDefault()
          setIsDragOver(false)
          const dropped = event.dataTransfer.files?.[0]
          if (dropped && dropped.type.startsWith("image/")) {
            loadSourceImageFile(dropped)
          }
        }}
      >
        <label className="flex flex-col gap-2 cursor-pointer">
          <span className="font-medium text-sm">
            {t("option:flashcards.occlusionSourceLabel", {
              defaultValue: "Source image (drop, browse, or Ctrl/Cmd+V paste)"
            })}
          </span>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            aria-label={t("option:flashcards.occlusionUploadSourceAria", {
              defaultValue: "Upload image occlusion source"
            })}
            onChange={handleSourceFileChange}
            className="text-sm"
          />
        </label>
      </div>

      {!sourceUrl ? (
        <Alert
          variant="info"
          title={t("option:flashcards.occlusionAwaitingImage", {
            defaultValue: "Choose or paste an image to begin authoring occlusions."
          })}
        />
      ) : (
        <Card size="small" styles={{ body: { padding: 12 } }}>
          <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_320px]">
            <div className="space-y-2">
              <div className="flex justify-center overflow-hidden rounded-md border border-border bg-black/5">
                <div className="relative inline-block max-w-full">
                  <img
                    src={sourceUrl}
                    alt={t("option:flashcards.occlusionPreviewAlt", {
                      defaultValue: "Image occlusion source preview"
                    })}
                    className="block max-w-full max-h-[420px] h-auto w-auto select-none"
                    draggable={false}
                  />
                  <div
                    ref={overlayRef}
                    data-testid="image-occlusion-overlay"
                    className="absolute inset-0 cursor-crosshair touch-none"
                    onPointerDown={handlePointerDown}
                    onPointerMove={handlePointerMove}
                    onPointerUp={handlePointerUp}
                    onPointerCancel={handlePointerCancel}
                    onPointerLeave={handlePointerUp}
                  >
                    {regions.map((region, index) => (
                      <button
                        key={region.id}
                        type="button"
                        data-testid={`image-occlusion-region-${region.id}`}
                        aria-label={t("option:flashcards.occlusionRegionAria", {
                          defaultValue: "Region {{index}}{{label}}",
                          index: index + 1,
                          label: region.label.trim() ? `: ${region.label.trim()}` : ""
                        })}
                        className={`absolute border-2 text-[11px] font-medium cursor-move ${
                          selectedRegionId === region.id
                            ? "border-amber-400 bg-amber-300/20"
                            : "border-sky-500 bg-sky-400/15"
                        }`}
                        style={{
                          left: `${region.x * 100}%`,
                          top: `${region.y * 100}%`,
                          width: `${region.width * 100}%`,
                          height: `${region.height * 100}%`
                        }}
                        onPointerDown={(event) => handleRegionPointerDown(event, region, "move")}
                        onClick={(event) => {
                          event.preventDefault()
                          event.stopPropagation()
                          setSelectedRegionId(region.id)
                        }}
                      >
                        <span className="absolute left-1 top-1 rounded bg-black/70 px-1 py-0.5 text-white pointer-events-none">
                          {index + 1}
                        </span>
                        <span
                          role="presentation"
                          title={t("option:flashcards.occlusionResizeHandle", {
                            defaultValue: "Drag to resize region"
                          })}
                          className="absolute -bottom-1 -right-1 h-3 w-3 rounded-sm border border-white bg-amber-500 cursor-nwse-resize"
                          onPointerDown={(event) => handleRegionPointerDown(event, region, "resize")}
                          onClick={(event) => event.stopPropagation()}
                        />
                      </button>
                    ))}
                    {draftRect && (
                      <div
                        className="absolute border-2 border-dashed border-white/90 bg-white/10"
                        style={{
                          left: `${draftRect.x * 100}%`,
                          top: `${draftRect.y * 100}%`,
                          width: `${draftRect.width * 100}%`,
                          height: `${draftRect.height * 100}%`
                        }}
                      />
                    )}
                  </div>
                </div>
              </div>
              <Text type="secondary" className="text-xs">
                {t("option:flashcards.occlusionCanvasHint", {
                  defaultValue:
                    "Drag on the image to draw a region, drag a region to move it, use the corner handle to resize, or press Delete to remove the selected region."
                })}
              </Text>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <Text strong>
                  {t("option:flashcards.occlusionRegionsTitle", {
                    defaultValue: "Regions"
                  })}
                </Text>
                <Text data-testid="image-occlusion-selected-region">{selectedRegionLabel}</Text>
              </div>

              {regions.length === 0 ? (
                <Alert
                  variant="info"
                  title={t("option:flashcards.occlusionNoRegions", {
                    defaultValue: "No regions yet. Draw on the image to add one."
                  })}
                />
              ) : (
                <div className="space-y-2">
                  {regions.map((region, index) => (
                    <Card
                      key={region.id}
                      size="small"
                      data-testid={`image-occlusion-region-row-${region.id}`}
                      className={
                        selectedRegionId === region.id ? "border-amber-400 shadow-sm" : undefined
                      }
                      title={t("option:flashcards.occlusionRegionTitle", {
                        defaultValue: "Region {{index}}",
                        index: index + 1
                      })}
                      extra={
                        <Button
                          type="text"
                          danger
                          size="small"
                          data-testid={`image-occlusion-remove-region-${region.id}`}
                          onClick={(event) => {
                            event.stopPropagation()
                            handleRemoveRegion(region.id)
                          }}
                        >
                          {t("common:remove", { defaultValue: "Remove" })}
                        </Button>
                      }
                      onClick={() => setSelectedRegionId(region.id)}
                    >
                      <div className="space-y-2">
                        <Input
                          value={region.label}
                          data-testid={`image-occlusion-region-label-${region.id}`}
                          placeholder={t("option:flashcards.occlusionLabelPlaceholder", {
                            defaultValue: "Answer label"
                          })}
                          onChange={(event) => handleLabelChange(region.id, event.target.value)}
                        />
                        <Text
                          type="secondary"
                          data-testid={`image-occlusion-region-geometry-${region.id}`}
                        >
                          {formatNormalizedOcclusionRect(region)}
                        </Text>
                      </div>
                    </Card>
                  ))}
                </div>
              )}
            </div>
          </div>
        </Card>
      )}
    </div>
  )
}

export default ImageOcclusionPanel
