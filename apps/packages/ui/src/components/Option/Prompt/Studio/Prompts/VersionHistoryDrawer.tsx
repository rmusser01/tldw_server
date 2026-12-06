import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Drawer, Timeline, Skeleton, notification, Tag, Empty, Segmented } from "antd"
import { History, Undo2, CheckCircle2 } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import {
  getPromptHistory,
  revertPrompt,
  getPrompt,
  type Prompt,
  type PromptVersion
} from "@/services/prompt-studio"
import {
  listPromptVersionsServer,
  restorePromptVersionServer,
  type ServerPromptVersion
} from "@/services/prompts-api"
import { PromptDiff } from "@/components/Common/PromptAssist/PromptDiff"
import { useConfirmDanger } from "@/components/Common/confirm-danger"
import { Button } from "@/components/Common/Button"
import { usePromptStudioStore } from "@/store/prompt-studio"

type VersionHistoryDrawerProps = {
  open: boolean
  promptId: number | null
  source?: "studio" | "library"
  onClose: () => void
  onRevertSuccess?: (context: {
    promptId: number
    revertedVersion: number
  }) => void
}

export const VersionHistoryDrawer: React.FC<VersionHistoryDrawerProps> = ({
  open,
  promptId,
  source = "studio",
  onClose,
  onRevertSuccess
}) => {
  const { t } = useTranslation(["settings", "common"])
  const queryClient = useQueryClient()
  const confirmDanger = useConfirmDanger()
  const [selectedVersionId, setSelectedVersionId] = React.useState<number | null>(
    null
  )
  const [compareMode, setCompareMode] = React.useState<"diff" | "side_by_side">("diff")

  const selectedProjectId = usePromptStudioStore((s) => s.selectedProjectId)
  const isLibrary = source === "library"

  const { data: promptResponse } = useQuery({
    queryKey: ["prompt-studio", "prompt", promptId],
    queryFn: () => getPrompt(promptId!),
    enabled: open && !isLibrary && promptId !== null
  })

  const { data: libraryVersionsResponse, status: libraryHistoryStatus } = useQuery({
    queryKey: ["prompts-library", "prompt-versions", promptId],
    queryFn: () => listPromptVersionsServer(promptId!),
    enabled: open && isLibrary && promptId !== null
  })

  const libraryVersions: ServerPromptVersion[] = libraryVersionsResponse ?? []

  const { data: studioHistoryResponse, status: studioHistoryStatus } = useQuery({
    queryKey: ["prompt-studio", "prompt-history", promptId],
    queryFn: () => getPromptHistory(promptId!),
    enabled: open && !isLibrary && promptId !== null
  })

  const historyStatus = isLibrary ? libraryHistoryStatus : studioHistoryStatus

  const versions: PromptVersion[] = React.useMemo(() => {
    if (isLibrary) {
      return libraryVersions.map((v) => ({
        id: v.version,
        version_number: v.version,
        name: v.name || `v${v.version}`,
        change_description: v.comment || undefined,
        created_at: v.created_at || ""
      }))
    }
    return ((studioHistoryResponse as any)?.data?.data ?? []) as PromptVersion[]
  }, [isLibrary, libraryVersions, studioHistoryResponse])

  const sortedVersions = React.useMemo(
    () => [...versions].sort((a, b) => b.version_number - a.version_number),
    [versions]
  )

  const currentPrompt: Prompt | null = React.useMemo(() => {
    if (isLibrary) {
      const latest = [...libraryVersions].sort((a, b) => b.version - a.version)[0]
      if (!latest) return null
      return {
        id: promptId ?? latest.version,
        project_id: 0,
        name: latest.name || "",
        version_number: latest.version,
        system_prompt: latest.system_prompt ?? "",
        user_prompt: latest.user_prompt ?? "",
        prompt_format: (latest.prompt_format as any) ?? "legacy",
        prompt_definition: latest.prompt_definition ?? null,
        change_description: latest.comment ?? undefined
      } as Prompt
    }
    return (promptResponse as any)?.data?.data ?? null
  }, [isLibrary, libraryVersions, promptId, promptResponse])

  const currentVersion = currentPrompt?.version_number

  React.useEffect(() => {
    if (!open) {
      setSelectedVersionId(null)
      return
    }
    if (sortedVersions.length === 0) {
      return
    }

    setSelectedVersionId((current) => {
      const existingSelection =
        current !== null
          ? sortedVersions.find((version) => version.id === current) ?? null
          : null

      if (
        existingSelection &&
        existingSelection.version_number !== currentVersion
      ) {
        return current
      }
      const preferredVersion =
        sortedVersions.find(
          (version) => version.version_number !== currentVersion
        ) ?? sortedVersions[0]
      return preferredVersion.id
    })
  }, [open, sortedVersions, currentVersion])

  const selectedVersionPromptId =
    !isLibrary && selectedVersionId !== null && selectedVersionId !== promptId
      ? selectedVersionId
      : null

  const {
    data: selectedVersionResponse,
    status: selectedVersionStatus,
    error: selectedVersionError
  } = useQuery({
    queryKey: ["prompt-studio", "prompt-version-preview", selectedVersionPromptId],
    queryFn: () => getPrompt(selectedVersionPromptId!),
    enabled: open && !isLibrary && selectedVersionPromptId !== null
  })

  const selectedVersionPrompt: Prompt | null = React.useMemo(() => {
    if (isLibrary) {
      const found = libraryVersions.find((v) => v.version === selectedVersionId)
      if (!found) return null
      return {
        id: found.version,
        project_id: 0,
        name: found.name || "",
        version_number: found.version,
        system_prompt: found.system_prompt ?? "",
        user_prompt: found.user_prompt ?? "",
        prompt_format: (found.prompt_format as any) ?? "legacy",
        prompt_definition: found.prompt_definition ?? null,
        change_description: found.comment ?? undefined
      } as Prompt
    }
    return selectedVersionId === promptId
      ? currentPrompt
      : ((selectedVersionResponse as any)?.data?.data ?? null)
  }, [
    isLibrary,
    libraryVersions,
    selectedVersionId,
    promptId,
    currentPrompt,
    selectedVersionResponse
  ])

  const selectedVersionMeta =
    sortedVersions.find((version) => version.id === selectedVersionId) ?? null

  const revertMutation = useMutation<unknown, any, number>({
    mutationFn: async (version: number): Promise<unknown> =>
      isLibrary
        ? restorePromptVersionServer(promptId!, version)
        : revertPrompt(promptId!, version),
    onSuccess: (_result, revertedVersion) => {
      if (isLibrary) {
        queryClient.invalidateQueries({
          queryKey: ["prompts-library", "prompt-versions", promptId]
        })
      } else {
        queryClient.invalidateQueries({
          queryKey: ["prompt-studio", "prompts", selectedProjectId]
        })
        queryClient.invalidateQueries({
          queryKey: ["prompt-studio", "prompt", promptId]
        })
        queryClient.invalidateQueries({
          queryKey: ["prompt-studio", "prompt-history", promptId]
        })
      }
      notification.success({
        message: t("managePrompts.studio.prompts.revertSuccess", {
          defaultValue: "Prompt reverted"
        }),
        description: t("managePrompts.studio.prompts.revertSuccessDesc", {
          defaultValue: "A new version has been created from the selected version."
        })
      })
      if (promptId !== null) {
        onRevertSuccess?.({ promptId, revertedVersion })
      }
    },
    onError: (error: any) => {
      notification.error({
        message: t("common:error.label", { defaultValue: "Error" }),
        description: error?.message || t("common:unknownError")
      })
    }
  })

  const handleRevert = async (version: PromptVersion) => {
    const ok = await confirmDanger({
      title: t("managePrompts.studio.prompts.revertConfirmTitle", {
        defaultValue: "Revert to version {{version}}?",
        version: version.version_number
      }),
      content: t("managePrompts.studio.prompts.revertConfirmContent", {
        defaultValue:
          "This will create a new version with the content from version {{version}}. The current version will be preserved in history.",
        version: version.version_number
      }),
      okText: t("managePrompts.studio.prompts.revertBtn", {
        defaultValue: "Revert"
      }),
      cancelText: t("common:cancel", { defaultValue: "Cancel" })
    })

    if (ok) {
      revertMutation.mutate(version.version_number)
    }
  }

  const formatDate = (dateStr?: string) => {
    if (!dateStr) return "-"
    return new Date(dateStr).toLocaleString()
  }

  const renderPromptPreviewCard = (
    label: string,
    prompt: Prompt | null,
    versionLabel: string,
    accentClassName: string
  ) => {
    const sections: Array<{ label: string; content: string }> = []

    if (prompt?.name?.trim()) {
      sections.push({
        label: t("managePrompts.form.name.label", {
          defaultValue: "Name"
        }),
        content: prompt.name.trim()
      })
    }

    if (prompt?.system_prompt?.trim()) {
      sections.push({
        label: t("managePrompts.form.systemPrompt.shortLabel", {
          defaultValue: "System"
        }),
        content: prompt.system_prompt.trim()
      })
    }

    if (prompt?.user_prompt?.trim()) {
      sections.push({
        label: t("managePrompts.form.userPrompt.shortLabel", {
          defaultValue: "User"
        }),
        content: prompt.user_prompt.trim()
      })
    }

    if (prompt?.prompt_format === "structured" && prompt.prompt_definition) {
      sections.push({
        label: t("managePrompts.studio.prompts.structuredDefinition", {
          defaultValue: "Structured definition"
        }),
        content: JSON.stringify(prompt.prompt_definition, null, 2)
      })
    }

    if (Array.isArray(prompt?.few_shot_examples) && prompt.few_shot_examples.length > 0) {
      sections.push({
        label: t("managePrompts.studio.prompts.fewShotExamples", {
          defaultValue: "Few-shot examples"
        }),
        content: JSON.stringify(prompt.few_shot_examples, null, 2)
      })
    }

    if (Array.isArray(prompt?.modules_config) && prompt.modules_config.length > 0) {
      sections.push({
        label: t("managePrompts.studio.prompts.modulesConfig", {
          defaultValue: "Modules config"
        }),
        content: JSON.stringify(prompt.modules_config, null, 2)
      })
    }

    if (sections.length === 0) {
      sections.push({
        label: t("managePrompts.studio.prompts.previewLabel", {
          defaultValue: "Preview"
        }),
        content: t("managePrompts.studio.prompts.previewEmpty", {
          defaultValue: "No prompt content is stored for this version."
        })
      })
    }

    return (
      <div className={`rounded-md border p-3 ${accentClassName}`}>
        <div className="mb-3 flex items-center justify-between gap-2">
          <div>
            <p className="text-sm font-medium text-text">{label}</p>
            <p className="text-xs text-text-muted">{versionLabel}</p>
          </div>
          {prompt?.change_description && <Tag>{prompt.change_description}</Tag>}
        </div>
        <div className="space-y-3">
          {sections.map((section) => (
            <div key={`${label}-${section.label}`}>
              <p className="mb-1 text-xs font-medium uppercase tracking-wide text-text-muted">
                {section.label}
              </p>
              <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded bg-bg p-2 text-xs text-text">
                {section.content}
              </pre>
            </div>
          ))}
        </div>
      </div>
    )
  }

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title={
        <span className="flex items-center gap-2">
          <History className="size-5" />
          {t("managePrompts.studio.prompts.versionHistoryTitle", {
            defaultValue: "Version History"
          })}
        </span>
      }
      styles={{ wrapper: { width: 480 } }}
      destroyOnHidden
    >
      {historyStatus === "pending" && <Skeleton paragraph={{ rows: 6 }} />}

      {historyStatus === "success" && versions.length === 0 && (
        <Empty
          description={t("managePrompts.studio.prompts.noVersionHistory", {
            defaultValue: "No version history available"
          })}
        />
      )}

      {historyStatus === "success" && versions.length > 0 && (
        <div className="space-y-6">
          <Timeline
            items={sortedVersions.map((version) => {
              const isCurrent = version.version_number === currentVersion
              const isSelected = version.id === selectedVersionId

              return {
                color: isCurrent ? "green" : "gray",
                dot: isCurrent ? (
                  <CheckCircle2 className="size-4 text-success" />
                ) : undefined,
                children: (
                  <div
                    className={`rounded-md border p-3 transition ${
                      isCurrent
                        ? "border-success/30 bg-success/5"
                        : "border-border bg-surface2/50"
                    } ${isSelected ? "ring-2 ring-primary/20" : ""}`}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedVersionId(version.id)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault()
                        setSelectedVersionId(version.id)
                      }
                    }}
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Tag color={isCurrent ? "green" : "default"}>
                          v{version.version_number}
                        </Tag>
                        {isCurrent && (
                          <span className="text-xs font-medium text-success">
                            {t("managePrompts.studio.prompts.currentVersion", {
                              defaultValue: "Current"
                            })}
                          </span>
                        )}
                      </div>
                      {!isCurrent && (
                        <Button
                          type="ghost"
                          size="sm"
                          onClick={(event) => {
                            event.stopPropagation()
                            void handleRevert(version)
                          }}
                          loading={revertMutation.isPending}
                        >
                          <Undo2 className="mr-1 size-3" />
                          {t("managePrompts.studio.prompts.revertBtn", {
                            defaultValue: "Revert"
                          })}
                        </Button>
                      )}
                    </div>

                    <div className="space-y-1">
                      <p className="text-sm font-medium">{version.name}</p>
                      {version.change_description && (
                        <p className="text-sm text-text-muted">
                          {version.change_description}
                        </p>
                      )}
                      <p className="text-xs text-text-muted">
                        {formatDate(version.created_at)}
                      </p>
                      {isSelected && (
                        <p className="text-xs text-primary">
                          {t("managePrompts.studio.prompts.previewSelectedHint", {
                            defaultValue: "Previewing this version below"
                          })}
                        </p>
                      )}
                    </div>
                  </div>
                )
              }
            })}
          />

          {selectedVersionMeta && (
            <div className="space-y-3 border-t border-border pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-sm font-medium text-text">
                    {t("managePrompts.studio.prompts.previewTitle", {
                      defaultValue: "Version preview"
                    })}
                  </p>
                  <p className="text-xs text-text-muted">
                    {t("managePrompts.studio.prompts.previewDescription", {
                      defaultValue:
                        "Compare the selected version with the current prompt before restoring it."
                    })}
                  </p>
                </div>
                <Segmented
                  size="small"
                  value={compareMode}
                  onChange={(val) => setCompareMode(val as "diff" | "side_by_side")}
                  options={[
                    {
                      label: t("managePrompts.sync.inlineDiffView", {
                        defaultValue: "Inline diff"
                      }),
                      value: "diff"
                    },
                    {
                      label: t("managePrompts.sync.sideBySideView", {
                        defaultValue: "Side by side"
                      }),
                      value: "side_by_side"
                    }
                  ]}
                />
              </div>

              {selectedVersionStatus === "pending" &&
                selectedVersionPromptId !== null && (
                  <Skeleton paragraph={{ rows: 4 }} />
                )}

              {selectedVersionStatus === "error" &&
                selectedVersionPromptId !== null && (
                  <Empty
                    description={
                      selectedVersionError instanceof Error
                        ? selectedVersionError.message
                        : t("managePrompts.studio.prompts.previewErrorTitle", {
                            defaultValue: "Unable to load selected version preview"
                          })
                    }
                  />
                )}

              {selectedVersionPrompt && currentPrompt && (
                compareMode === "diff" ? (
                  <div className="space-y-3" data-testid="version-history-inline-diff">
                    {selectedVersionPrompt.name !== currentPrompt.name && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.form.name.label", {
                            defaultValue: "Name"
                          })}{" "}
                          (v{selectedVersionMeta.version_number} → v{currentVersion ?? "-"})
                        </p>
                        <PromptDiff
                          original={selectedVersionPrompt.name ?? ""}
                          candidate={currentPrompt.name ?? ""}
                        />
                      </div>
                    )}
                    {(selectedVersionPrompt.system_prompt || currentPrompt.system_prompt) && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.form.systemPrompt.shortLabel", {
                            defaultValue: "System"
                          })}{" "}
                          (v{selectedVersionMeta.version_number} → v{currentVersion ?? "-"})
                        </p>
                        <PromptDiff
                          original={selectedVersionPrompt.system_prompt ?? ""}
                          candidate={currentPrompt.system_prompt ?? ""}
                        />
                      </div>
                    )}
                    {(selectedVersionPrompt.user_prompt || currentPrompt.user_prompt) && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.form.userPrompt.shortLabel", {
                            defaultValue: "User"
                          })}{" "}
                          (v{selectedVersionMeta.version_number} → v{currentVersion ?? "-"})
                        </p>
                        <PromptDiff
                          original={selectedVersionPrompt.user_prompt ?? ""}
                          candidate={currentPrompt.user_prompt ?? ""}
                        />
                      </div>
                    )}
                    {(selectedVersionPrompt.prompt_definition || currentPrompt.prompt_definition) && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.studio.prompts.structuredDefinition", {
                            defaultValue: "Structured definition"
                          })}
                        </p>
                        <PromptDiff
                          original={
                            selectedVersionPrompt.prompt_definition
                              ? JSON.stringify(selectedVersionPrompt.prompt_definition, null, 2)
                              : ""
                          }
                          candidate={
                            currentPrompt.prompt_definition
                              ? JSON.stringify(currentPrompt.prompt_definition, null, 2)
                              : ""
                          }
                        />
                      </div>
                    )}
                    {((Array.isArray(selectedVersionPrompt.few_shot_examples) &&
                      selectedVersionPrompt.few_shot_examples.length > 0) ||
                      (Array.isArray(currentPrompt.few_shot_examples) &&
                        currentPrompt.few_shot_examples.length > 0)) && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.studio.prompts.fewShotExamples", {
                            defaultValue: "Few-shot examples"
                          })}
                        </p>
                        <PromptDiff
                          original={
                            selectedVersionPrompt.few_shot_examples
                              ? JSON.stringify(selectedVersionPrompt.few_shot_examples, null, 2)
                              : ""
                          }
                          candidate={
                            currentPrompt.few_shot_examples
                              ? JSON.stringify(currentPrompt.few_shot_examples, null, 2)
                              : ""
                          }
                        />
                      </div>
                    )}
                    {((Array.isArray(selectedVersionPrompt.modules_config) &&
                      selectedVersionPrompt.modules_config.length > 0) ||
                      (Array.isArray(currentPrompt.modules_config) &&
                        currentPrompt.modules_config.length > 0)) && (
                      <div className="space-y-1">
                        <p className="text-xs font-medium uppercase tracking-wide text-text-muted">
                          {t("managePrompts.studio.prompts.modulesConfig", {
                            defaultValue: "Modules config"
                          })}
                        </p>
                        <PromptDiff
                          original={
                            selectedVersionPrompt.modules_config
                              ? JSON.stringify(selectedVersionPrompt.modules_config, null, 2)
                              : ""
                          }
                          candidate={
                            currentPrompt.modules_config
                              ? JSON.stringify(currentPrompt.modules_config, null, 2)
                              : ""
                          }
                        />
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="grid gap-3">
                    {renderPromptPreviewCard(
                      t("managePrompts.studio.prompts.previewSelectedVersion", {
                        defaultValue: "Selected version"
                      }),
                      selectedVersionPrompt,
                      `v${selectedVersionMeta.version_number}`,
                      "border-primary/20 bg-primary/5"
                    )}
                    {renderPromptPreviewCard(
                      t("managePrompts.studio.prompts.previewCurrentVersion", {
                        defaultValue: "Current version"
                      }),
                      currentPrompt,
                      `v${currentVersion ?? "-"}`,
                      "border-border bg-surface2/50"
                    )}
                  </div>
                )
              )}
            </div>
          )}
        </div>
      )}
    </Drawer>
  )
}
