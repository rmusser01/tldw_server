import React from "react"
import { Modal, Tree, Empty, Spin, Input, Button, message as staticMessage } from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import type { TreeProps } from "antd"
import { Folder, Plus } from "lucide-react"
import { useTranslation } from "react-i18next"
import { shallow } from "zustand/shallow"
import { useFolderStore, type FolderTreeNode, type FolderOperation } from "@/store/folder"
import { describeChatFolderCreateRequestError, describeChatOrganizationLoadError, describeChatOrganizationRequestErrors, getOrganizationRequestFailures } from "@/utils/server-error-message"
import { useFolderPickerRead } from "./useFolderPickerRead"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

type BulkFolderPickerModalProps = {
  open: boolean
  operation?: FolderOperation
  conversationIds: string[]
  onClose: () => void
  onSuccess?: () => void
}

export const BulkFolderPickerModal: React.FC<BulkFolderPickerModalProps> = ({
  open,
  operation,
  conversationIds,
  onClose,
  onSuccess
}) => {
  const { t } = useTranslation(["sidepanel", "common"])
  const message = useAnnouncingMessage(staticMessage)
  const [selectedFolderIds, setSelectedFolderIds] = React.useState<number[]>([])
  const [newFolderName, setNewFolderName] = React.useState("")
  const [isCreating, setIsCreating] = React.useState(false)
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
    folderTree,
    isLoading,
    folderApiAvailable,
    serverDataScope,
    error,
    addConversationToFolder,
    createFolder,
    refreshFromServer
  } = useFolderStore(
    (state) => ({
      folderTree: state.getFolderTree(),
      isLoading: state.isLoading,
      folderApiAvailable: state.folderApiAvailable,
      serverDataScope: state.serverDataScope,
      error: state.error,
      addConversationToFolder: state.addConversationToFolder,
      createFolder: state.createFolder,
      refreshFromServer: state.refreshFromServer
    }),
    shallow
  )

  const { refresh, scopeRefusal } = useFolderPickerRead({ open, operation: scopedOperation, isCurrent, refreshFromServer })

  const ready = !scopedOperation || (serverDataScope === scopedOperation &&
    isCurrent() && !isLoading && !error && !scopeRefusal && folderApiAvailable === true)

  React.useEffect(() => {
    setIsSaving(false)
    setIsCreating(false)
    if (!open || scopedOperation) {
      setSelectedFolderIds([])
      setNewFolderName("")
    }
  }, [open, scopedOperation, lifetime])

  const treeData: TreeProps["treeData"] = React.useMemo(() => {
    const buildTreeData = (
      nodes: FolderTreeNode[]
    ): TreeProps["treeData"] => {
      return nodes.map((node) => ({
        key: node.key,
        title: (
          <span className="flex items-center gap-1.5">
            <Folder className="size-3.5 text-text-muted" />
            <span>{node.title}</span>
            {node.itemCount > 0 && (
              <span className="text-xs text-text-subtle">({node.itemCount})</span>
            )}
          </span>
        ),
        children: node.children.length > 0 ? buildTreeData(node.children) : undefined
      }))
    }
    return buildTreeData(folderTree)
  }, [folderTree])

  const handleCheck: TreeProps["onCheck"] = (checked) => {
    if (Array.isArray(checked)) {
      setSelectedFolderIds(checked.map(Number))
      return
    }

    if (checked && typeof checked === "object" && "checked" in checked) {
      setSelectedFolderIds((checked.checked ?? []).map(Number))
    }
  }

  const handleCreateFolder = async () => {
    if (!isCurrent() || !ready || isCreating || !newFolderName.trim()) return
    setIsCreating(true)
    let failure: unknown
    try {
      const created = await createFolder(newFolderName.trim(), undefined, scopedOperation)
      if (isCurrent() && created) {
        setNewFolderName("")
        setSelectedFolderIds((prev) => [...prev, created.id])
        return
      }
    } catch (error) {
      failure = error
    } finally {
      if (isCurrent()) setIsCreating(false)
    }
    if (!isCurrent()) return
    const feedback = describeChatFolderCreateRequestError(failure, t)
    message.error(feedback.copy)
    if (feedback.checkList) void refresh()
  }

  const handleClose = () => {
    if (lifetimeRef.current === lifetime) lifetimeRef.current = null
    if (scopedOperation) useFolderStore.getState().releaseServerData(scopedOperation)
    onClose()
  }

  const handleSave = async () => {
    if (!isCurrent() || !ready || isSaving) return
    if (conversationIds.length === 0 || selectedFolderIds.length === 0) return
    setIsSaving(true)
    const tasks = conversationIds.flatMap((conversationId) => selectedFolderIds.map((folderId) => ({ conversationId, folderId })))
    const results: PromiseSettledResult<boolean>[] = []
    try {
      // Limit concurrent requests to avoid large bursts on bulk apply.
      const maxConcurrentRequests = 12

      for (let i = 0; i < tasks.length; i += maxConcurrentRequests) {
        if (!isCurrent()) return
        const chunk = tasks.slice(i, i + maxConcurrentRequests).map(async ({ conversationId, folderId }) => {
          if (!isCurrent()) return false
          return addConversationToFolder(conversationId, folderId, scopedOperation)
        })
        const settled = await Promise.allSettled(chunk)
        results.push(...settled)
        if (settled.some((result) => result.status === "rejected" && isRequestConfigScopeChangedError(result.reason))) break
      }
    } finally {
      if (isCurrent()) setIsSaving(false)
    }
    if (!isCurrent()) return
    const failures = getOrganizationRequestFailures(results)
    if (failures.length > 0) {
      const feedback = describeChatOrganizationRequestErrors(failures, t, "folders", { saved: results.length - failures.length, total: tasks.length })
      message.error(feedback.copy)
      if (feedback.checkList) void refresh()
      return
    }
    message.success(t("sidepanel:multiSelect.folderApplySuccess", "Folders applied to selected chats."))
    onSuccess?.()
    if (isCurrent()) handleClose()
  }

  const renderContent = () => {
    if (scopedOperation && !ready && !(serverDataScope === scopedOperation && folderApiAvailable === false)) {
      if (serverDataScope === scopedOperation && isLoading) return <div className="flex items-center justify-center py-8"><Spin /></div>
      const readError = scopeRefusal ?? (serverDataScope === scopedOperation ? error : null)
      return <div role="status" className="space-y-3">
        <p>{readError
          ? describeChatOrganizationLoadError(readError, t, "folders")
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
            "sidepanel:folderPicker.notAvailable",
            "Folder organization is not available on this server"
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

    if (folderTree.length === 0) {
      return (
        <div className="space-y-4">
          <Empty
            description={t(
              "sidepanel:folderPicker.noFolders",
              "No folders yet. Create one below."
            )}
            image={Empty.PRESENTED_IMAGE_SIMPLE}
          />
          <div className="flex gap-2">
            <Input
              placeholder={t(
                "sidepanel:folderPicker.newFolderPlaceholder",
                "New folder name"
              )}
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              onPressEnter={handleCreateFolder}
            />
            <Button
              type="primary"
              icon={<Plus className="size-4" />}
              onClick={handleCreateFolder}
              loading={isCreating}
              disabled={!ready || isSaving || !newFolderName.trim()}
            >
              {t("common:create", "Create")}
            </Button>
          </div>
        </div>
      )
    }

    return (
      <div className="space-y-4">
        <Tree
          checkable
          defaultExpandAll
          checkedKeys={selectedFolderIds}
          onCheck={handleCheck}
          treeData={treeData}
          className="bg-transparent"
        />
        <div className="border-t border-border pt-4">
          <div className="text-caption text-text-muted mb-2">
            {t("sidepanel:folderPicker.createNew", "Create new folder")}
          </div>
          <div className="flex gap-2">
            <Input
              placeholder={t(
                "sidepanel:folderPicker.newFolderPlaceholder",
                "New folder name"
              )}
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              onPressEnter={handleCreateFolder}
              size="small"
            />
            <Button
              size="small"
              icon={<Plus className="size-3" />}
              onClick={handleCreateFolder}
              loading={isCreating}
              disabled={!ready || isSaving || !newFolderName.trim()}
            >
              {t("common:add", "Add")}
            </Button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <Modal
      open={open}
      title={t("sidepanel:multiSelect.addToFolder", "Add to folders")}
      onCancel={handleClose}
      onOk={handleSave}
      okText={t("common:save", "Save")}
      cancelText={t("common:cancel", "Cancel")}
      okButtonProps={{
        loading: isSaving,
        disabled:
          !ready || isLoading || folderApiAvailable === false ||
          conversationIds.length === 0 ||
          selectedFolderIds.length === 0
      }}
      destroyOnHidden
    >
      {renderContent()}
    </Modal>
  )
}

export default BulkFolderPickerModal
