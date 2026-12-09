import React from "react"
import { Button, InputNumber, Modal, Select, Space, Spin, Typography } from "antd"
import { Trash2, UserPlus } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert, Badge } from "@/components/ui/primitives"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { Deck, DeckShareRole, DeckVisibility } from "@/services/flashcards"
import {
  useDeckSharesQuery,
  useDeleteDeckShareMutation,
  useUpdateDeckMutation,
  useUpsertDeckShareMutation
} from "../hooks"

const { Text } = Typography

interface DeckShareModalProps {
  deck: Deck | null
  open: boolean
  onClose: () => void
}

const formatErrorDetail = (error: unknown, fallback: string): string => {
  if (error instanceof Error && error.message.trim()) {
    return error.message
  }
  return fallback
}

export const DeckShareModal: React.FC<DeckShareModalProps> = ({
  deck,
  open,
  onClose
}) => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const [userId, setUserId] = React.useState<number | null>(null)
  const [role, setRole] = React.useState<DeckShareRole>("viewer")
  const [visibility, setVisibility] = React.useState<DeckVisibility>(
    deck?.visibility ?? "private"
  )
  const [currentVersion, setCurrentVersion] = React.useState<number | undefined>(
    deck?.version
  )
  const [removingUserId, setRemovingUserId] = React.useState<number | null>(null)

  const visibilitySelectId = React.useId()
  const userIdInputId = React.useId()
  const roleSelectId = React.useId()

  React.useEffect(() => {
    setVisibility(deck?.visibility ?? "private")
    setCurrentVersion(deck?.version)
    setUserId(null)
    setRole("viewer")
    setRemovingUserId(null)
  }, [deck?.id, deck?.visibility, deck?.version, open])

  const sharesQuery = useDeckSharesQuery(deck?.id, { enabled: open && deck != null })
  const upsertShareMutation = useUpsertDeckShareMutation()
  const deleteShareMutation = useDeleteDeckShareMutation()
  const updateDeckMutation = useUpdateDeckMutation()

  const isValidUserId =
    typeof userId === "number" && Number.isInteger(userId) && userId >= 1

  const handleSaveVisibility = async (next: DeckVisibility) => {
    if (!deck || next === visibility) return
    const previousVisibility = visibility
    setVisibility(next)
    try {
      const updated = await updateDeckMutation.mutateAsync({
        deckId: deck.id,
        update: { visibility: next, expected_version: currentVersion ?? deck.version }
      })
      if (updated && typeof updated.version === "number") {
        setCurrentVersion(updated.version)
      }
      message.success(
        t("option:flashcards.deckVisibilityUpdated", {
          defaultValue: "Deck visibility updated."
        })
      )
    } catch (error) {
      setVisibility(previousVisibility)
      message.error(
        formatErrorDetail(
          error,
          t("option:flashcards.deckVisibilityUpdateFailed", {
            defaultValue: "Failed to update deck visibility."
          })
        )
      )
    }
  }

  const handleAddShare = async () => {
    if (!deck || !isValidUserId) return
    try {
      await upsertShareMutation.mutateAsync({ deckId: deck.id, userId, role })
      setUserId(null)
      setRole("viewer")
      message.success(
        t("option:flashcards.deckShareAdded", { defaultValue: "Deck shared." })
      )
    } catch (error) {
      message.error(
        formatErrorDetail(
          error,
          t("option:flashcards.deckShareAddFailed", {
            defaultValue: "Failed to share deck with user."
          })
        )
      )
    }
  }

  const handleRemoveShare = async (targetUserId: number) => {
    if (!deck) return
    setRemovingUserId(targetUserId)
    try {
      await deleteShareMutation.mutateAsync({ deckId: deck.id, userId: targetUserId })
      message.success(
        t("option:flashcards.deckShareRemoved", { defaultValue: "Share removed." })
      )
    } catch (error) {
      message.error(
        formatErrorDetail(
          error,
          t("option:flashcards.deckShareRemoveFailed", {
            defaultValue: "Failed to remove share."
          })
        )
      )
    } finally {
      setRemovingUserId(null)
    }
  }

  return (
    <Modal
      open={open && deck != null}
      onCancel={onClose}
      footer={null}
      title={
        deck
          ? t("option:flashcards.shareDeckTitle", {
              defaultValue: "Share deck: {{name}}",
              name: deck.name
            })
          : ""
      }
    >
      <div className="space-y-4 pt-2" data-testid="flashcards-deck-share-modal">
        <div>
          <label
            htmlFor={visibilitySelectId}
            className="mb-1 block text-sm font-semibold text-text"
          >
            {t("option:flashcards.deckVisibilityLabel", { defaultValue: "Deck visibility" })}
          </label>
          <Select
            id={visibilitySelectId}
            aria-label={t("option:flashcards.deckVisibilityLabel", {
              defaultValue: "Deck visibility"
            })}
            className="w-full"
            value={visibility}
            loading={updateDeckMutation.isPending}
            disabled={updateDeckMutation.isPending}
            onChange={(val) => void handleSaveVisibility(val as DeckVisibility)}
            options={[
              { value: "private", label: "Private (only you & explicit shares)" },
              { value: "team", label: "Team" },
              { value: "org", label: "Organization" },
              { value: "public", label: "Public" }
            ]}
          />
        </div>

        <form
          onSubmit={(event) => {
            event.preventDefault()
            void handleAddShare()
          }}
        >
          <label
            htmlFor={userIdInputId}
            className="mb-1 block text-sm font-semibold text-text"
          >
            {t("option:flashcards.shareWithUserLabel", { defaultValue: "Share with user ID" })}
          </label>
          <Space.Compact className="w-full">
            <InputNumber
              id={userIdInputId}
              aria-label={t("option:flashcards.shareWithUserLabel", {
                defaultValue: "Share with user ID"
              })}
              min={1}
              precision={0}
              placeholder="User ID"
              value={userId}
              onChange={(val) => setUserId(typeof val === "number" ? val : null)}
              onPressEnter={() => void handleAddShare()}
              className="flex-1"
            />
            <Select
              id={roleSelectId}
              aria-label={t("option:flashcards.shareRoleLabel", {
                defaultValue: "Share role"
              })}
              value={role}
              onChange={(val) => setRole(val as DeckShareRole)}
              style={{ width: 120 }}
              options={[
                { value: "viewer", label: "Viewer" },
                { value: "editor", label: "Editor" }
              ]}
            />
            <Button
              type="primary"
              htmlType="submit"
              icon={<UserPlus className="size-4" aria-hidden="true" />}
              disabled={!isValidUserId}
              loading={upsertShareMutation.isPending}
            >
              {t("option:flashcards.share", { defaultValue: "Share" })}
            </Button>
          </Space.Compact>
        </form>

        <div>
          <Text strong className="mb-2 block text-sm">
            {t("option:flashcards.currentSharesLabel", { defaultValue: "Active shares" })}
          </Text>
          {sharesQuery.isLoading ? (
            <div role="status" aria-live="polite">
              <Spin size="small" />
            </div>
          ) : sharesQuery.isError ? (
            <Alert
              variant="error"
              title={t("option:flashcards.deckSharesLoadFailed", {
                defaultValue: "Could not load active shares for this deck."
              })}
            />
          ) : (sharesQuery.data?.length ?? 0) === 0 ? (
            <Text type="secondary" className="text-xs">
              {t("option:flashcards.noDeckShares", {
                defaultValue: "Not shared with any individual users yet."
              })}
            </Text>
          ) : (
            <ul
              className="m-0 list-none space-y-1.5 p-0"
              aria-label={t("option:flashcards.currentSharesLabel", {
                defaultValue: "Active shares"
              })}
            >
              {(sharesQuery.data ?? []).map((share) => (
                <li
                  key={share.user_id}
                  className="flex items-center justify-between rounded border border-border px-2.5 py-1.5 text-sm"
                >
                  <Space size="small">
                    <span className="font-mono text-xs">User #{share.user_id}</span>
                    <Badge variant="secondary" size="sm">
                      {share.role}
                    </Badge>
                  </Space>
                  <Button
                    type="text"
                    size="small"
                    danger
                    loading={removingUserId === share.user_id}
                    disabled={deleteShareMutation.isPending && removingUserId !== share.user_id}
                    icon={<Trash2 className="size-3.5" aria-hidden="true" />}
                    aria-label={t("option:flashcards.removeDeckShareAria", {
                      defaultValue: "Remove share for user #{{userId}}",
                      userId: share.user_id
                    })}
                    onClick={() => void handleRemoveShare(share.user_id)}
                  />
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Modal>
  )
}

export default DeckShareModal
