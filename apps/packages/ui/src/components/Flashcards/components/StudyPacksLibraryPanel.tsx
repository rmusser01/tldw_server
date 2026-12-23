import React from "react"
import { Button, Card, Drawer, Empty, Modal, Space, Spin, Tag, Typography } from "antd"
import { Play, Plus, RefreshCw, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import {
  useDeleteStudyPackMutation,
  useStudyPackJobsQuery,
  useStudyPackQuery,
  useStudyPackRegenerateMutation,
  useStudyPacksListQuery
} from "../hooks"
import { FLASHCARDS_DRAWER_WRAPPER_STYLE } from "../constants/drawer-tokens"

const { Text, Title } = Typography

interface StudyPacksLibraryPanelProps {
  workspaceId?: string | null
  includeWorkspaceItems?: boolean
  onStudyDeck?: (deckId: number) => void
  onCreateStudyPack?: () => void
}

export const StudyPacksLibraryPanel: React.FC<StudyPacksLibraryPanelProps> = ({
  workspaceId,
  includeWorkspaceItems = true,
  onStudyDeck,
  onCreateStudyPack
}) => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const [selectedPackId, setSelectedPackId] = React.useState<number | null>(null)

  const packsQuery = useStudyPacksListQuery({
    workspaceId: workspaceId ?? null,
    includeWorkspaceItems
  })
  const jobsQuery = useStudyPackJobsQuery({ limit: 20 })
  const packDetailQuery = useStudyPackQuery(selectedPackId, {
    enabled: selectedPackId != null
  })
  const regenerateMutation = useStudyPackRegenerateMutation()
  const deleteMutation = useDeleteStudyPackMutation()

  const packs = packsQuery.data?.items ?? []
  const jobs = jobsQuery.data?.jobs ?? []

  const handleRegenerate = async (packId: number) => {
    try {
      await regenerateMutation.mutateAsync(packId)
      message.success(
        t("option:flashcards.studyPackRegenerateQueued", {
          defaultValue: "Study pack regeneration queued."
        })
      )
    } catch {
      message.error(
        t("option:flashcards.studyPackRegenerateFailed", {
          defaultValue: "Failed to queue study pack regeneration."
        })
      )
    }
  }

  const handleDelete = (packId: number, title: string, version: number) => {
    Modal.confirm({
      title: t("option:flashcards.deleteStudyPackTitle", {
        defaultValue: "Delete study pack?"
      }),
      content: t("option:flashcards.deleteStudyPackBody", {
        defaultValue:
          'Delete "{{title}}"? Generated flashcards and decks will remain intact.',
        title
      }),
      okText: t("common:delete", { defaultValue: "Delete" }),
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await deleteMutation.mutateAsync({ packId, expectedVersion: version })
          if (selectedPackId === packId) setSelectedPackId(null)
          message.success(
            t("option:flashcards.studyPackDeleted", {
              defaultValue: "Study pack deleted."
            })
          )
        } catch {
          message.error(
            t("option:flashcards.studyPackDeleteFailed", {
              defaultValue: "Failed to delete study pack."
            })
          )
        }
      }
    })
  }

  return (
    <div className="space-y-4" data-testid="flashcards-study-packs-library">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <Title level={4} className="!mb-0">
            {t("option:flashcards.studyPacksLibraryTitle", {
              defaultValue: "Study Packs"
            })}
          </Title>
          <Text type="secondary" className="text-sm">
            {t("option:flashcards.studyPacksLibrarySubtitle", {
              defaultValue:
                "Inspect generated study packs, monitor background jobs, regenerate decks, or clean up old packs."
            })}
          </Text>
        </div>
        {onCreateStudyPack && (
          <Button
            type="primary"
            icon={<Plus className="size-4" />}
            onClick={onCreateStudyPack}
            data-testid="study-packs-library-create"
          >
            {t("option:flashcards.newStudyPack", { defaultValue: "New study pack" })}
          </Button>
        )}
      </div>

      {jobs.length > 0 && (
        <Card
          size="small"
          title={t("option:flashcards.studyPackJobsTitle", {
            defaultValue: "Recent Study Pack jobs"
          })}
          data-testid="study-packs-jobs-card"
        >
          <div className="flex flex-col gap-2">
            {jobs.slice(0, 8).map((job) => (
              <div
                key={job.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-border px-3 py-2 text-sm"
              >
                <span className="font-mono text-xs text-text-muted">
                  Job #{job.id}
                </span>
                <Tag
                  color={
                    job.status === "completed"
                      ? "success"
                      : job.status === "failed"
                        ? "error"
                        : job.status === "running" || job.status === "queued"
                          ? "processing"
                          : "default"
                  }
                >
                  {job.status}
                </Tag>
              </div>
            ))}
          </div>
        </Card>
      )}

      {packsQuery.isLoading ? (
        <div className="flex justify-center py-8">
          <Spin />
        </div>
      ) : packs.length === 0 ? (
        <Card size="small">
          <Empty
            description={t("option:flashcards.studyPacksEmpty", {
              defaultValue: "No study packs yet."
            })}
          >
            {onCreateStudyPack && (
              <Button type="primary" onClick={onCreateStudyPack}>
                {t("option:flashcards.createFirstStudyPack", {
                  defaultValue: "Create study pack"
                })}
              </Button>
            )}
          </Empty>
        </Card>
      ) : (
        <div className="space-y-2">
          {packs.map((pack) => (
            <Card
              key={pack.id}
              size="small"
              data-testid={`study-pack-row-${pack.id}`}
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <Text strong className="truncate">
                      {pack.title}
                    </Text>
                    <Tag color={pack.status === "active" ? "green" : "default"}>
                      {pack.status}
                    </Tag>
                    {pack.workspace_id && (
                      <Tag color="cyan">
                        {t("option:flashcards.workspaceDeckBadge", {
                          defaultValue: "Workspace"
                        })}
                      </Tag>
                    )}
                  </div>
                  {pack.created_at && (
                    <Text type="secondary" className="text-xs">
                      {new Date(pack.created_at).toLocaleString()}
                    </Text>
                  )}
                </div>
                <Space wrap size="small">
                  {pack.deck_id != null && onStudyDeck && (
                    <Button
                      type="primary"
                      size="small"
                      icon={<Play className="size-3.5" />}
                      onClick={() => onStudyDeck(pack.deck_id!)}
                    >
                      {t("option:flashcards.studyDeck", { defaultValue: "Study" })}
                    </Button>
                  )}
                  <Button
                    size="small"
                    onClick={() => setSelectedPackId(pack.id)}
                  >
                    {t("common:details", { defaultValue: "Details" })}
                  </Button>
                  <Button
                    size="small"
                    icon={<RefreshCw className="size-3.5" />}
                    loading={regenerateMutation.isPending}
                    onClick={() => void handleRegenerate(pack.id)}
                  >
                    {t("option:flashcards.regenerate", { defaultValue: "Regenerate" })}
                  </Button>
                  <Button
                    size="small"
                    danger
                    icon={<Trash2 className="size-3.5" />}
                    onClick={() => handleDelete(pack.id, pack.title, pack.version)}
                  >
                    {t("common:delete", { defaultValue: "Delete" })}
                  </Button>
                </Space>
              </div>
            </Card>
          ))}
        </div>
      )}

      <Drawer
        open={selectedPackId != null}
        onClose={() => setSelectedPackId(null)}
        title={
          packDetailQuery.data?.title ??
          t("option:flashcards.studyPackDetails", { defaultValue: "Study Pack details" })
        }
        styles={{ wrapper: FLASHCARDS_DRAWER_WRAPPER_STYLE }}
      >
        {packDetailQuery.isLoading ? (
          <Spin />
        ) : packDetailQuery.data ? (
          <div className="space-y-3 text-sm">
            <div>
              <Text strong>{t("common:status", { defaultValue: "Status" })}: </Text>
              <Tag>{packDetailQuery.data.status}</Tag>
            </div>
            {packDetailQuery.data.deck_id != null && (
              <div>
                <Text strong>Deck ID: </Text>
                <span className="font-mono">{packDetailQuery.data.deck_id}</span>
              </div>
            )}
            <div>
              <Text strong className="block mb-1">
                {t("option:flashcards.studyPackSources", { defaultValue: "Sources" })}
              </Text>
              <pre className="max-h-72 overflow-auto rounded border border-border bg-surface2 p-2 text-xs">
                {JSON.stringify(packDetailQuery.data.source_bundle_json, null, 2)}
              </pre>
            </div>
          </div>
        ) : null}
      </Drawer>
    </div>
  )
}

export default StudyPacksLibraryPanel
