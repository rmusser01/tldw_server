import React, { useEffect, useId, useRef, useState } from "react"
import { Button, Checkbox, Modal, Select, Spin } from "antd"
import type { TFunction } from "i18next"

export type ItemsCleanupPreset = "read" | "older7" | "older30" | "custom"

export interface ItemsCleanupOptions {
  olderThanDays: number | undefined
  readOnly: boolean
  excludeQueued: boolean
}

export interface ItemsCleanupPreviewResult {
  deletable: number
  skipped_queued_count: number
  capped: boolean
  limit: number
}

export interface ItemsCleanupModalProps {
  open: boolean
  preset: ItemsCleanupPreset
  scopeLabel: string
  onPreview: (options: ItemsCleanupOptions) => Promise<ItemsCleanupPreviewResult>
  onConfirm: (options: ItemsCleanupOptions) => Promise<void>
  onClose: () => void
  t: TFunction<["watchlists", "common"]>
}

interface PreviewState {
  key: string
  result?: ItemsCleanupPreviewResult
  error?: boolean
}

const AGE_VALUES = [
  { value: "any", days: undefined },
  { value: "7", days: 7 },
  { value: "14", days: 14 },
  { value: "30", days: 30 },
  { value: "90", days: 90 }
] as const

const getPresetDefaults = (preset: ItemsCleanupPreset): ItemsCleanupOptions => {
  switch (preset) {
    case "read":
      return { olderThanDays: undefined, readOnly: true, excludeQueued: true }
    case "older7":
      return { olderThanDays: 7, readOnly: false, excludeQueued: true }
    case "older30":
      return { olderThanDays: 30, readOnly: false, excludeQueued: true }
    case "custom":
      return { olderThanDays: undefined, readOnly: false, excludeQueued: true }
  }
}

const daysToSelectValue = (days: number | undefined): string =>
  days == null ? "any" : String(days)

const selectValueToDays = (value: string): number | undefined => {
  const matched = AGE_VALUES.find((entry) => entry.value === value)
  return matched ? matched.days : undefined
}

export const ItemsCleanupModal: React.FC<ItemsCleanupModalProps> = ({
  open,
  preset,
  scopeLabel,
  onPreview,
  onConfirm,
  onClose,
  t
}) => {
  const ageSelectId = useId()
  const [preview, setPreview] = useState<PreviewState | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [prevOpen, setPrevOpen] = useState(open)
  const [openSession, setOpenSession] = useState(0)
  const requestGenRef = useRef(0)

  if (prevOpen !== open) {
    setPrevOpen(open)
    if (open) {
      setOpenSession((current) => current + 1)
    } else {
      setPreview(null)
    }
  }

  const activeKey = `${openSession}:${open ? "1" : "0"}:${preset}`
  const [draft, setDraft] = useState<{ key: string; options: ItemsCleanupOptions }>(() => ({
    key: activeKey,
    options: getPresetDefaults(preset)
  }))
  const options = draft.key === activeKey ? draft.options : getPresetDefaults(preset)
  const { olderThanDays, readOnly, excludeQueued } = options

  const requestKey = `${activeKey}:${olderThanDays ?? "any"}:${readOnly ? "1" : "0"}:${excludeQueued ? "1" : "0"}`

  const updateOptions = (patch: Partial<ItemsCleanupOptions>) => {
    setDraft({
      key: activeKey,
      options: {
        olderThanDays,
        readOnly,
        excludeQueued,
        ...patch
      }
    })
  }

  useEffect(() => {
    if (!open) {
      requestGenRef.current += 1
      return
    }
    const gen = requestGenRef.current + 1
    requestGenRef.current = gen
    let active = true
    const currentOptions: ItemsCleanupOptions = { olderThanDays, readOnly, excludeQueued }
    void onPreview(currentOptions).then(
      (result) => {
        if (!active || requestGenRef.current !== gen) return
        setPreview({ key: requestKey, result })
      },
      () => {
        if (!active || requestGenRef.current !== gen) return
        setPreview({ key: requestKey, error: true })
      }
    )
    return () => {
      active = false
    }
  }, [excludeQueued, olderThanDays, onPreview, open, readOnly, requestKey])

  const isLoading = open && preview?.key !== requestKey
  const activeResult = preview?.key === requestKey ? preview.result : undefined
  const hasError = preview?.key === requestKey && Boolean(preview.error)
  const deletableCount = activeResult?.deletable ?? 0
  const confirmDisabled = isLoading || hasError || deletableCount === 0 || submitting

  const handleConfirm = async () => {
    if (confirmDisabled) return
    setSubmitting(true)
    try {
      await onConfirm({ olderThanDays, readOnly, excludeQueued })
    } catch {
      // Caller reports the failure; keep the modal open so the user can retry or adjust options.
    } finally {
      setSubmitting(false)
    }
  }

  const ageOptions = [
    { label: t("watchlists:items.cleanup.ageAny", "Any age"), value: "any" },
    { label: t("watchlists:items.cleanup.age7", "Older than 7 days"), value: "7" },
    { label: t("watchlists:items.cleanup.age14", "Older than 14 days"), value: "14" },
    { label: t("watchlists:items.cleanup.age30", "Older than 30 days"), value: "30" },
    { label: t("watchlists:items.cleanup.age90", "Older than 90 days"), value: "90" }
  ]

  return (
    <Modal
      rootClassName="watchlists-portal"
      title={t("watchlists:items.cleanup.title", "Clean up updates")}
      open={open}
      onCancel={() => {
        if (!submitting) onClose()
      }}
      closable={!submitting}
      maskClosable={!submitting}
      destroyOnHidden
      footer={
        <div className="flex items-center justify-end gap-2">
          <Button disabled={submitting} onClick={onClose}>
            {t("common:cancel", "Cancel")}
          </Button>
          <Button
            type="primary"
            danger
            loading={submitting}
            disabled={confirmDisabled}
            onClick={() => void handleConfirm()}
            data-testid="watchlists-items-cleanup-confirm"
          >
            {t("watchlists:items.cleanup.confirm", "Delete updates")}
          </Button>
        </div>
      }
    >
      <div className="space-y-4" data-testid="watchlists-items-cleanup-modal">
        <div className="flex items-baseline justify-between gap-3 border-b border-border pb-2.5 text-sm">
          <span className="text-text-muted">{t("watchlists:items.cleanup.scope", "Scope")}</span>
          <span className="truncate font-medium text-text">{scopeLabel}</span>
        </div>

        <div className="space-y-3">
          <div className="flex flex-col gap-1.5">
            <label htmlFor={ageSelectId} className="text-sm font-medium text-text">
              {t("watchlists:items.cleanup.ageLabel", "Age")}
            </label>
            <Select<string>
              id={ageSelectId}
              aria-label={t("watchlists:items.cleanup.ageLabel", "Age")}
              value={daysToSelectValue(olderThanDays)}
              options={ageOptions}
              disabled={submitting}
              onChange={(value) => updateOptions({ olderThanDays: selectValueToDays(value) })}
              className="w-full"
            />
          </div>

          <div className="flex flex-col gap-2">
            <Checkbox
              checked={readOnly}
              disabled={submitting}
              onChange={(event) => updateOptions({ readOnly: event.target.checked })}
            >
              {t("watchlists:items.cleanup.readOnly", "Read items only")}
            </Checkbox>

            <Checkbox
              checked={excludeQueued}
              disabled={submitting}
              onChange={(event) => updateOptions({ excludeQueued: event.target.checked })}
              data-testid="watchlists-items-cleanup-exclude-queued"
            >
              {t("watchlists:items.cleanup.excludeQueued", "Keep items queued for a briefing")}
            </Checkbox>
          </div>
        </div>

        <div
          className="rounded-lg border border-border bg-surface2/50 px-3 py-2.5 text-sm"
          aria-live="polite"
        >
          {isLoading ? (
            <div className="flex items-center gap-2 text-text-muted">
              <Spin size="small" />
              <span>{t("watchlists:items.cleanup.loading", "Calculating matching updates…")}</span>
            </div>
          ) : hasError ? (
            <p role="alert" className="m-0 text-danger">
              {t(
                "watchlists:items.cleanup.previewError",
                "Could not preview cleanup count. Adjust options or try again."
              )}
            </p>
          ) : (
            <div className="space-y-1">
              <p className="m-0 font-medium text-text">
                {t("watchlists:items.cleanup.willDelete", "Will delete {{count}} updates", {
                  count: deletableCount
                })}
              </p>
              {activeResult && activeResult.skipped_queued_count > 0 && (
                <p className="m-0 text-xs text-text-muted">
                  {t(
                    "watchlists:items.cleanup.skippedQueued",
                    "{{skipped}} items queued for a briefing will be kept.",
                    { skipped: activeResult.skipped_queued_count }
                  )}
                </p>
              )}
              {activeResult?.capped && (
                <p className="m-0 text-xs text-text-muted">
                  {t(
                    "watchlists:items.cleanup.cappedNotice",
                    "Preview is capped at {{limit}} updates per cleanup. Run cleanup again for remaining matches.",
                    { limit: activeResult.limit }
                  )}
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </Modal>
  )
}
