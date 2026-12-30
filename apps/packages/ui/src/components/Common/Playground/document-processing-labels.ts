import type {
  DocumentProcessingMode,
  DocumentProcessingRecoveryAction,
  DocumentProcessingStatus,
  DocumentProcessingTurnMetadata
} from "@/db/dexie/types"

type Translate = (
  key: string,
  fallback: string,
  options?: Record<string, unknown>
) => unknown

export const toDisplayText = (value: unknown): string =>
  typeof value === "string" ? value : String(value ?? "")

export const documentProcessingStatusLabel = (
  status: DocumentProcessingTurnMetadata["status"] | DocumentProcessingStatus | undefined,
  t: Translate
): string => {
  switch (status) {
    case "waiting_for_files":
      return toDisplayText(
        t("playground:documentProcessing.waiting", "Waiting for files")
      )
    case "preflighting":
      return toDisplayText(
        t("playground:documentProcessing.preflighting", "Checking documents")
      )
    case "pending":
      return toDisplayText(
        t("playground:documentProcessing.pending", "Ready to process")
      )
    case "processing":
      return toDisplayText(
        t("playground:documentProcessing.processing", "Processing documents")
      )
    case "ready":
      return toDisplayText(
        t("playground:documentProcessing.ready", "Documents ready")
      )
    case "blocked":
      return toDisplayText(
        t(
          "playground:documentProcessing.blocked",
          "Document processing blocked"
        )
      )
    case "failed":
      return toDisplayText(
        t("playground:documentProcessing.failed", "Document processing failed")
      )
    case "sending_prompt":
      return toDisplayText(
        t("playground:documentProcessing.sending", "Sending prompt")
      )
    case "cancelled":
      return toDisplayText(
        t("playground:documentProcessing.cancelled", "Processing cancelled")
      )
    default:
      return toDisplayText(
        t("playground:documentProcessing.processing", "Processing documents")
      )
  }
}

export const documentProcessingModeLabel = (
  mode: DocumentProcessingMode | undefined,
  t: Translate
): string => {
  if (mode === "ocr_pages") {
    return toDisplayText(
      t("playground:documentProcessing.ocrPages", "OCR pages")
    )
  }
  if (mode === "ingest_to_library") {
    return toDisplayText(
      t(
        "playground:documentProcessing.ingestToLibrary",
        "Ingest to library"
      )
    )
  }
  return toDisplayText(
    t("playground:documentProcessing.addToChat", "Add to chat")
  )
}

const recoveryModes = new Map<DocumentProcessingRecoveryAction, DocumentProcessingMode>([
  ["switch_to_add_to_chat", "add_to_chat"],
  ["switch_to_ocr", "ocr_pages"],
  ["switch_to_ingest", "ingest_to_library"]
])

export const documentProcessingRecoveryHint = (
  actions: readonly DocumentProcessingRecoveryAction[] | undefined,
  t: Translate,
  status?: DocumentProcessingTurnMetadata["status"]
): string => {
  if (status === "processing") {
    return toDisplayText(t("playground:documentProcessing.waitBeforeSend",
      "Wait for the document to finish processing before sending."))
  }
  const suggestedMode = actions?.map((action) => recoveryModes.get(action)).find(Boolean)
  if (suggestedMode) {
    return toDisplayText(t("playground:documentProcessing.switchModeBeforeSend",
      "Choose {{mode}} for the attachment, then try sending again.",
      { mode: documentProcessingModeLabel(suggestedMode, t) }))
  }
  if (actions?.includes("retry")) {
    return toDisplayText(t("playground:documentProcessing.retryBeforeSend",
      "Retry preparing the document or remove it before sending."))
  }
  return toDisplayText(t("playground:documentProcessing.reviewBeforeSend",
    "Review the attachment options or remove the document before sending."))
}
