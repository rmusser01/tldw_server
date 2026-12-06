import React from "react"
import type { TFunction } from "i18next"
import type { ChatDropResult } from "@/components/Chat/composer/hooks/useComposerAttachments"

type DropFeedback = { type: "info" | "warning"; message: string }

const stopDrag = (event: React.DragEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

/** The full chat surface receives drops; the composer reports what it actually retained. */
export function usePlaygroundDropTarget(t: TFunction<["playground", "common"]>) {
  const [dragging, setDragging] = React.useState(false)
  const [droppedFiles, setDroppedFiles] = React.useState<File[]>([])
  const processing = React.useRef(false)
  const [dropFeedback, setDropFeedback] = React.useState<DropFeedback | null>(null)

  React.useEffect(() => {
    if (!dropFeedback || processing.current) return
    const timer = setTimeout(() => setDropFeedback(null), 6000)
    return () => clearTimeout(timer)
  }, [dropFeedback])

  const onDropComplete = (result: ChatDropResult | null) => {
    processing.current = false
    setDroppedFiles([])
    if (!result) {
      setDropFeedback(null)
      return
    }
    const { attached, extraImages, rejected, overLimit } = result
    const messages: string[] = []
    if (attached.length === 1) {
      messages.push(t("playground:drop.attachedSingle", { name: attached[0], defaultValue: "Attached {{name}}." }))
    } else if (attached.length > 1) {
      messages.push(t("playground:drop.attachedMultiple", { count: attached.length, defaultValue: "Attached {{count}} files." }))
    }
    if (extraImages.length) messages.push(t("playground:drop.extraImages", {
      names: extraImages.join(", "), defaultValue: "Each message supports one image. Send {{names}} separately."
    }))
    if (rejected.length) messages.push(t("playground:drop.rejected", {
      names: rejected.join(", "), defaultValue: "Could not attach {{names}}."
    }))
    if (overLimit.length) messages.push(t("playground:drop.overLimit", {
      names: overLimit.join(", "), defaultValue: "Drop {{names}} separately. Up to five files can be dropped at once."
    }))
    setDropFeedback({
      type: extraImages.length || rejected.length || overLimit.length ? "warning" : "info",
      message: messages.join(" ")
    })
  }

  const dropHandlers = {
    onDragOver: stopDrag,
    onDragEnter(event: React.DragEvent) {
      stopDrag(event)
      setDragging(true)
    },
    onDragLeave(event: React.DragEvent) {
      stopDrag(event)
      setDragging(false)
    },
    onDrop(event: React.DragEvent) {
      stopDrag(event)
      setDragging(false)
      const files = Array.from(event.dataTransfer.files)
      if (!files.length) return
      if (processing.current) {
        setDropFeedback({ type: "warning", message: t("playground:drop.busy", {
          names: files.map(file => file.name).join(", "), defaultValue: "Wait for this drop to finish, then try {{names}} again."
        }) })
        return
      }
      processing.current = true
      setDroppedFiles(files)
      setDropFeedback({ type: "info", message: t("playground:drop.preparing", "Preparing dropped files…") })
    }
  }

  return { dragging, droppedFiles, dropFeedback, dropHandlers, onDropComplete }
}
