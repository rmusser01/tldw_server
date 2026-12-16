import React from "react"
import { Modal, Tree, Empty, Spin, Input, Button, message as staticMessage } from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import type { TreeProps } from "antd"
import { Folder, Plus } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useFolderStore, type FolderOperation } from "@/store/folder"
import { describeChatFolderCreateRequestError, describeChatOrganizationLoadError, describeChatOrganizationRequestErrors } from "@/utils/server-error-message"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { useFolderPickerRead } from "./useFolderPickerRead"

type FolderPickerModalProps = {
  open: boolean
  onClose: () => void
  conversationId: string | null
  onSuccess?: () => void
  /**
   * The account and view the picker was opened for. With it, folders are read
   * and changed only for that account, and nothing is written once it is no
   * longer current (an account switch, another chat).
   */
  operation?: FolderOperation
}

/**
 * Choose the folders one chat belongs to: the ones it is in start ticked, and
 * unticking one removes the chat from it.
 */
export const FolderPickerModal: React.FC<FolderPickerModalProps> = ({
  open,
  onClose,
  conversationId,
  onSuccess,
  operation
}) => {
  const { t } = useTranslation(["sidepanel", "common"])
  const message = useAnnouncingMessage(staticMessage)
  const [selectedFolderIds, setSelectedFolderIds] = React.useState<number[]>([])
  const [newFolderName, setNewFolderName] = React.useState("")
  const [isCreating, setIsCreating] = React.useState(false)
  const [isSaving, setIsSaving] = React.useState(false)
  const lifetime = React.useMemo(() => ({ open, operation, conversationId }), [open, operation, conversationId])
  const lifetimeRef = React.useRef<typeof lifetime | null>(null)
  const isCurrent = React.useCallback(() => lifetimeRef.current === lifetime &&
    (!operation || operation.isCurrent()), [lifetime, operation])
  const scopedOperation = React.useMemo<FolderOperation | undefined>(() => operation
    ? { requestScope: operation.requestScope, isCurrent }
    : undefined, [operation, isCurrent])
  React.useLayoutEffect(() => {
    if (open) lifetimeRef.current = lifetime
    setIsCreating(false)
    setIsSaving(false)
    setNewFolderName("")
    return () => {
      if (lifetimeRef.current === lifetime) lifetimeRef.current = null
      if (scopedOperation) useFolderStore.getState().releaseServerData(scopedOperation)
    }
  }, [open, lifetime, scopedOperation])

  const {
    folders,
    isLoading,
    error,
    folderApiAvailable,
    serverDataScope,
    getFolderTree,
    getFoldersForConversation,
    addConversationToFolder,
    removeConversationFromFolder,
    createFolder,
    refreshFromServer
  } = useFolderStore()
  const { refresh, scopeRefusal } = useFolderPickerRead({ open, operation: scopedOperation, isCurrent, refreshFromServer })
  // A captured picker works only on the snapshot it read for its account.
  const ready = scopedOperation
    ? serverDataScope === scopedOperation && isCurrent() && !isLoading && !error && !scopeRefusal && folderApiAvailable === true
    : !isLoading

  // Pre-select the folders that already contain this conversation, once their
  // memberships are known.
  const preselectedFor = React.useRef<typeof lifetime | null>(null)
  React.useEffect(() => {
    if (!open) {
      preselectedFor.current = null
      return
    }
    if (!conversationId || !ready || preselectedFor.current === lifetime) return
    preselectedFor.current = lifetime
    setSelectedFolderIds(getFoldersForConversation(conversationId).map((f) => f.id))
  }, [open, conversationId, ready, getFoldersForConversation, lifetime])

  const folderTree = React.useMemo(() => {
    return getFolderTree()
  }, [getFolderTree, folders])

  const treeData: TreeProps["treeData"] = React.useMemo(() => {
    const buildTreeData = (
      nodes: ReturnType<typeof getFolderTree>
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
    if (!newFolderName.trim() || !ready || !isCurrent() || isCreating) return
    setIsCreating(true)
    let failure: unknown
    try {
      const created = await createFolder(newFolderName.trim(), undefined, scopedOperation)
      if (created && isCurrent()) {
        setNewFolderName("")
        // Auto-select the newly created folder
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

  const handleSave = async () => {
    if (!conversationId || !ready || !isCurrent() || isSaving) return
    setIsSaving(true)
    try {
      const existingFolders = getFoldersForConversation(conversationId)
      const existingIds = new Set(existingFolders.map((f) => f.id))
      const selectedSet = new Set(selectedFolderIds)
      const changes = [
        ...existingFolders.filter(({ id }) => !selectedSet.has(id)).map(({ id }) => ({ id, apply: removeConversationFromFolder })),
        ...selectedFolderIds.filter((id) => !existingIds.has(id)).map((id) => ({ id, apply: addConversationToFolder }))
      ]
      const failures: unknown[] = []
      let saved = 0
      for (const { id, apply } of changes) {
        if (!isCurrent()) return
        try {
          if (await apply(conversationId, id, scopedOperation)) saved++
          else failures.push(undefined)
        } catch (error) {
          failures.push(error)
          if (isRequestConfigScopeChangedError(error)) break
        }
      }

      if (!isCurrent()) return
      if (failures.length > 0) {
        const feedback = describeChatOrganizationRequestErrors(failures, t, "folders", { saved, total: changes.length })
        message.error(feedback.copy)
        if (feedback.checkList) void refresh()
        return
      }
      onSuccess?.()
      onClose()
    } finally {
      if (isCurrent()) setIsSaving(false)
    }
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

    if (folders.filter((f) => !f.deleted).length === 0) {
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
              disabled={!newFolderName.trim()}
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
              disabled={!newFolderName.trim()}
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
      title={t("sidepanel:folderPicker.title", "Add to folder")}
      onCancel={onClose}
      onOk={handleSave}
      okText={t("common:save", "Save")}
      cancelText={t("common:cancel", "Cancel")}
      okButtonProps={{ loading: isSaving, disabled: folderApiAvailable === false || !ready }}
      destroyOnHidden
    >
      {renderContent()}
    </Modal>
  )
}

export default FolderPickerModal
