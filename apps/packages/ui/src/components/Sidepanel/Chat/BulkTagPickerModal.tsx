import React from "react"
import { Modal, Empty, Spin, Select, Button, message as staticMessage } from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { useTranslation } from "react-i18next"
import { shallow } from "zustand/shallow"
import { useFolderStore, type FolderOperation } from "@/store/folder"
import { describeChatOrganizationLoadError, describeChatOrganizationRequestErrors, getOrganizationRequestFailures } from "@/utils/server-error-message"
import { useFolderPickerRead } from "./useFolderPickerRead"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

type BulkTagPickerModalProps = {
  open: boolean
  operation?: FolderOperation
  conversationIds: string[]
  onClose: () => void
  onSuccess?: () => void
}

const normalizeTag = (value: string) => value.trim()

export const BulkTagPickerModal: React.FC<BulkTagPickerModalProps> = ({
  open,
  operation,
  conversationIds,
  onClose,
  onSuccess
}) => {
  const { t } = useTranslation(["sidepanel", "common"])
  const message = useAnnouncingMessage(staticMessage)
  const [selectedTags, setSelectedTags] = React.useState<string[]>([])
  const [isSaving, setIsSaving] = React.useState(false)
  const selectionKey = JSON.stringify(conversationIds)
  const lifetime = React.useMemo(() => ({ open, operation, selectionKey }), [open, operation, selectionKey])
  const lifetimeRef = React.useRef<typeof lifetime | null>(null)
  const isCurrent = React.useCallback(() => lifetimeRef.current === lifetime &&
    (!operation || operation.isCurrent()), [lifetime, operation])
  const scopedOperation = React.useMemo<FolderOperation | undefined>(() => operation
    ? { requestScope: operation.requestScope, isCurrent }
    : undefined, [operation, isCurrent])
  React.useLayoutEffect(() => {
    if (open) lifetimeRef.current = lifetime
    return () => {
      if (lifetimeRef.current === lifetime) lifetimeRef.current = null
      if (scopedOperation) useFolderStore.getState().releaseServerData(scopedOperation)
    }
  }, [open, lifetime, scopedOperation])

  const {
    keywords,
    isLoading,
    folderApiAvailable,
    serverDataScope,
    error,
    ensureKeyword,
    addKeywordToConversation,
    refreshFromServer
  } = useFolderStore(
    (state) => ({
      keywords: state.keywords,
      isLoading: state.isLoading,
      folderApiAvailable: state.folderApiAvailable,
      serverDataScope: state.serverDataScope,
      error: state.error,
      ensureKeyword: state.ensureKeyword,
      addKeywordToConversation: state.addKeywordToConversation,
      refreshFromServer: state.refreshFromServer
    }),
    shallow
  )

  const { refresh, scopeRefusal } = useFolderPickerRead({ open, operation: scopedOperation, isCurrent, refreshFromServer })

  const ready = !scopedOperation || (serverDataScope === scopedOperation &&
    isCurrent() && !isLoading && !error && !scopeRefusal && folderApiAvailable === true)

  React.useEffect(() => {
    setIsSaving(false)
    if (!open || scopedOperation) {
      setSelectedTags([])
    }
  }, [open, scopedOperation, lifetime])

  const keywordOptions = React.useMemo(
    () =>
      keywords
        .filter((keyword) => !keyword.deleted)
        .map((keyword) => ({
          label: keyword.keyword,
          value: keyword.keyword
        })),
    [keywords]
  )

  const handleClose = () => {
    if (lifetimeRef.current === lifetime) lifetimeRef.current = null
    if (scopedOperation) useFolderStore.getState().releaseServerData(scopedOperation)
    onClose()
  }

  const handleSave = async () => {
    if (!isCurrent() || !ready || isSaving) return
    const normalizedTags = selectedTags
      .map(normalizeTag)
      .filter(Boolean)
    const uniqueTags = Array.from(
      new Map(normalizedTags.map((tag) => [tag.toLowerCase(), tag])).values()
    )

    if (uniqueTags.length === 0) return
    if (conversationIds.length === 0) return

    setIsSaving(true)
    let failures: unknown[] = []
    let saved = 0
    try {
      const keywords = await Promise.allSettled(uniqueTags.map(async (tag) => ensureKeyword(tag, scopedOperation)))
      if (!isCurrent()) return
      failures = getOrganizationRequestFailures(keywords)
      if (!failures.some(isRequestConfigScopeChangedError)) {
        const keywordIds = keywords.flatMap((result) => result.status === "fulfilled" && result.value ? [result.value.id] : [])
        const tasks = conversationIds.flatMap((conversationId) =>
          keywordIds.map(async (keywordId) => {
            if (!isCurrent()) return false
            return addKeywordToConversation(conversationId, keywordId, scopedOperation)
          })
        )
        const results = await Promise.allSettled(tasks)
        const failedLinks = getOrganizationRequestFailures(results)
        failures.push(...failedLinks)
        saved = results.length - failedLinks.length
      }
    } finally {
      if (isCurrent()) setIsSaving(false)
    }
    if (!isCurrent()) return
    if (failures.length > 0) {
      const feedback = describeChatOrganizationRequestErrors(failures, t, "tags", { saved, total: conversationIds.length * uniqueTags.length })
      message.error(feedback.copy)
      if (feedback.checkList) void refresh()
      return
    }
    message.success(t("sidepanel:multiSelect.tagsApplySuccess", "Tags applied to selected chats."))
    onSuccess?.()
    if (isCurrent()) handleClose()
  }

  const renderContent = () => {
    if (scopedOperation && !ready && !(serverDataScope === scopedOperation && folderApiAvailable === false)) {
      if (serverDataScope === scopedOperation && isLoading) return <div className="flex items-center justify-center py-8"><Spin /></div>
      const readError = scopeRefusal ?? (serverDataScope === scopedOperation ? error : null)
      return <div role="status" className="space-y-3">
        <p>{readError
          ? describeChatOrganizationLoadError(readError, t, "tags")
          : t("sidepanel:multiSelect.organizationRefreshRequired", "Refresh folders and tags for this account.")}</p>
        {!scopeRefusal && <Button onClick={() => void refresh()}>
          {t("common:retry", "Retry")}
        </Button>}
      </div>
    }
    if (folderApiAvailable === false) {
      return (
        <Empty
          description={t(
            "sidepanel:multiSelect.tagsUnavailable",
            "Tags are not available on this server"
          )}
          image={Empty.PRESENTED_IMAGE_SIMPLE}
        />
      )
    }

    if (isLoading) {
      return (
        <div className="flex items-center justify-center py-8">
          <Spin />
        </div>
      )
    }

    return (
      <div className="space-y-2">
        <div className="text-caption text-text-muted">
          {t("sidepanel:multiSelect.tagsHint", "Add tags to the selected chats.")}
        </div>
        <Select
          mode="tags"
          value={selectedTags}
          onChange={(vals) => setSelectedTags(vals as string[])}
          options={keywordOptions}
          placeholder={t(
            "sidepanel:multiSelect.tagsPlaceholder",
            "Add tags..."
          )}
          className="w-full"
        />
      </div>
    )
  }

  return (
    <Modal
      open={open}
      title={t("sidepanel:multiSelect.addTags", "Add tags")}
      onCancel={handleClose}
      onOk={handleSave}
      okText={t("common:save", "Save")}
      cancelText={t("common:cancel", "Cancel")}
      okButtonProps={{
        loading: isSaving,
        disabled:
          !ready || isLoading || folderApiAvailable === false ||
          conversationIds.length === 0 ||
          selectedTags.length === 0
      }}
      destroyOnHidden
    >
      {renderContent()}
    </Modal>
  )
}

export default BulkTagPickerModal
