import React from "react"
import { Button, InputNumber, Modal, Select, Space, Spin, Tag, Typography } from "antd"
import { Trash2, UserPlus } from "lucide-react"
import { useTranslation } from "react-i18next"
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

  React.useEffect(() => {
    setVisibility(deck?.visibility ?? "private")
  }, [deck?.id, deck?.visibility])

  const sharesQuery = useDeckSharesQuery(deck?.id, { enabled: open && deck != null })
  const upsertShareMutation = useUpsertDeckShareMutation()
  const deleteShareMutation = useDeleteDeckShareMutation()
  const updateDeckMutation = useUpdateDeckMutation()

  const handleSaveVisibility = async (next: DeckVisibility) => {
    if (!deck) return
    setVisibility(next)
    try {
      await updateDeckMutation.mutateAsync({
        deckId: deck.id,
        update: { visibility: next, expected_version: deck.version }
      })
      message.success(
        t("option:flashcards.deckVisibilityUpdated", {
          defaultValue: "Deck visibility updated."
        })
      )
    } catch {
      message.error(
        t("option:flashcards.deckVisibilityUpdateFailed", {
          defaultValue: "Failed to update deck visibility."
        })
      )
    }
  }

  const handleAddShare = async () => {
    if (!deck || userId == null || userId < 1) return
    try {
      await upsertShareMutation.mutateAsync({ deckId: deck.id, userId, role })
      setUserId(null)
      message.success(
        t("option:flashcards.deckShareAdded", { defaultValue: "Deck shared." })
      )
    } catch {
      message.error(
        t("option:flashcards.deckShareAddFailed", {
          defaultValue: "Failed to share deck with user."
        })
      )
    }
  }

  const handleRemoveShare = async (targetUserId: number) => {
    if (!deck) return
    try {
      await deleteShareMutation.mutateAsync({ deckId: deck.id, userId: targetUserId })
      message.success(
        t("option:flashcards.deckShareRemoved", { defaultValue: "Share removed." })
      )
    } catch {
      message.error(
        t("option:flashcards.deckShareRemoveFailed", {
          defaultValue: "Failed to remove share."
        })
      )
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
          <Text strong className="block mb-1 text-sm">
            {t("option:flashcards.deckVisibilityLabel", { defaultValue: "Deck visibility" })}
          </Text>
          <Select
            className="w-full"
            value={visibility}
            loading={updateDeckMutation.isPending}
            onChange={(val) => void handleSaveVisibility(val as DeckVisibility)}
            options={[
              { value: "private", label: "Private (only you & explicit shares)" },
              { value: "team", label: "Team" },
              { value: "org", label: "Organization" },
              { value: "public", label: "Public" }
            ]}
          />
        </div>

        <div>
          <Text strong className="block mb-1 text-sm">
            {t("option:flashcards.shareWithUserLabel", { defaultValue: "Share with user ID" })}
          </Text>
          <Space.Compact className="w-full">
            <InputNumber
              min={1}
              placeholder="User ID"
              value={userId}
              onChange={(val) => setUserId(typeof val === "number" ? val : null)}
              className="flex-1"
            />
            <Select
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
              icon={<UserPlus className="size-4" />}
              disabled={userId == null}
              loading={upsertShareMutation.isPending}
              onClick={() => void handleAddShare()}
            >
              {t("option:flashcards.share", { defaultValue: "Share" })}
            </Button>
          </Space.Compact>
        </div>

        <div>
          <Text strong className="block mb-2 text-sm">
            {t("option:flashcards.currentSharesLabel", { defaultValue: "Active shares" })}
          </Text>
          {sharesQuery.isLoading ? (
            <Spin size="small" />
          ) : (sharesQuery.data?.length ?? 0) === 0 ? (
            <Text type="secondary" className="text-xs">
              {t("option:flashcards.noDeckShares", {
                defaultValue: "Not shared with any individual users yet."
              })}
            </Text>
          ) : (
            <div className="space-y-1.5">
              {(sharesQuery.data ?? []).map((share) => (
                <div
                  key={share.user_id}
                  className="flex items-center justify-between rounded border border-border px-2.5 py-1.5 text-sm"
                >
                  <Space size="small">
                    <span className="font-mono text-xs">User #{share.user_id}</span>
                    <Tag>{share.role}</Tag>
                  </Space>
                  <Button
                    type="text"
                    size="small"
                    danger
                    icon={<Trash2 className="size-3.5" />}
                    onClick={() => void handleRemoveShare(share.user_id)}
                  />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </Modal>
  )
}

export default DeckShareModal
