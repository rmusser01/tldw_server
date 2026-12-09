import React from "react"
import { Button, Card, Empty, Modal, Space, Spin, Tag, Typography } from "antd"
import { Calendar, Plus, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import {
  useDeleteSourceReviewPlanMutation,
  useSourceReviewPlansQuery
} from "../hooks"
import { SourceReviewPlanDrawer } from "./SourceReviewPlanDrawer"

const { Text, Title } = Typography

export const SourceReviewPlansPanel: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const [drawerOpen, setDrawerOpen] = React.useState(false)

  const plansQuery = useSourceReviewPlansQuery({ enabled: true })
  const deletePlanMutation = useDeleteSourceReviewPlanMutation()
  const plans = plansQuery.data?.items ?? []

  const handleDeletePlan = (planId: number, title: string) => {
    Modal.confirm({
      title: t("option:flashcards.deleteSourceReviewPlanTitle", {
        defaultValue: "Delete review plan?"
      }),
      content: t("option:flashcards.deleteSourceReviewPlanBody", {
        defaultValue: 'Delete "{{title}}" and all remaining scheduled occurrences?',
        title
      }),
      okText: t("common:delete", { defaultValue: "Delete" }),
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await deletePlanMutation.mutateAsync(planId)
          message.success(
            t("option:flashcards.sourceReviewPlanDeleted", {
              defaultValue: "Source review plan deleted."
            })
          )
        } catch {
          message.error(
            t("option:flashcards.sourceReviewPlanDeleteFailed", {
              defaultValue: "Failed to delete source review plan."
            })
          )
        }
      }
    })
  }

  return (
    <div className="space-y-4" data-testid="flashcards-source-review-plans-panel">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <Title level={4} className="!mb-0">
            {t("option:flashcards.sourceReviewPlansTitle", {
              defaultValue: "Source Review Plans"
            })}
          </Title>
          <Text type="secondary" className="text-sm">
            {t("option:flashcards.sourceReviewPlansSubtitle", {
              defaultValue:
                "View upcoming spaced reread, quiz, and flashcard review schedules or delete plans you no longer need."
            })}
          </Text>
        </div>
        <Button
          type="primary"
          icon={<Plus className="size-4" />}
          onClick={() => setDrawerOpen(true)}
          data-testid="source-review-plans-create"
        >
          {t("option:flashcards.newReviewPlan", { defaultValue: "New review plan" })}
        </Button>
      </div>

      {plansQuery.isLoading ? (
        <div className="flex justify-center py-8">
          <Spin />
        </div>
      ) : plans.length === 0 ? (
        <Card size="small">
          <Empty
            description={t("option:flashcards.sourceReviewPlansEmpty", {
              defaultValue: "No source review plans scheduled yet."
            })}
          >
            <Button type="primary" onClick={() => setDrawerOpen(true)}>
              {t("option:flashcards.scheduleSourceReview", {
                defaultValue: "Schedule source review"
              })}
            </Button>
          </Empty>
        </Card>
      ) : (
        <div className="space-y-2">
          {plans.map((plan) => {
            const pendingCount = plan.occurrences.filter(
              (occ) => occ.status === "pending" || occ.status === "in_progress"
            ).length
            const completedCount = plan.occurrences.filter(
              (occ) => occ.status === "completed"
            ).length
            const nextPending = plan.occurrences.find(
              (occ) => occ.status === "pending" || occ.status === "in_progress"
            )
            return (
              <Card
                key={plan.id}
                size="small"
                data-testid={`source-review-plan-row-${plan.id}`}
              >
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <Calendar className="size-4 text-primary" aria-hidden="true" />
                      <Text strong>{plan.title}</Text>
                      <Tag>{plan.source_bundle.items.length} sources</Tag>
                      <Tag color="blue">{pendingCount} upcoming</Tag>
                      <Tag color="green">{completedCount} completed</Tag>
                    </div>
                    <Text type="secondary" className="block text-xs">
                      {nextPending
                        ? t("option:flashcards.sourceReviewNextOccurrence", {
                            defaultValue: "Next: {{activity}} on {{date}}",
                            activity: nextPending.activity_type,
                            date: new Date(nextPending.due_at).toLocaleDateString()
                          })
                        : t("option:flashcards.sourceReviewAllDone", {
                            defaultValue: "All scheduled occurrences finished."
                          })}
                    </Text>
                  </div>
                  <Space>
                    <Button
                      size="small"
                      danger
                      icon={<Trash2 className="size-3.5" />}
                      loading={deletePlanMutation.isPending}
                      onClick={() => handleDeletePlan(plan.id, plan.title)}
                    >
                      {t("common:delete", { defaultValue: "Delete" })}
                    </Button>
                  </Space>
                </div>
              </Card>
            )
          })}
        </div>
      )}

      <SourceReviewPlanDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
      />
    </div>
  )
}

export default SourceReviewPlansPanel
