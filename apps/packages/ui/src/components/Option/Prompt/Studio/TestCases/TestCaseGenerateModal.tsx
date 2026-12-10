import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Modal, Form, Input, InputNumber, Select, notification, Spin } from "antd"
import { Sparkles } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import {
  generateTestCases,
  listPrompts,
  type GenerateTestCasesPayload,
  type Prompt
} from "@/services/prompt-studio"
import { Button } from "@/components/Common/Button"
import {
  StudioModelTargetFields,
  useStudioModelTarget
} from "../StudioModelTargetFields"
import { Alert as DsAlert } from "@/components/ui/primitives"

type TestCaseGenerateModalProps = {
  open: boolean
  projectId: number
  onClose: () => void
}

type FormValues = {
  prompt_id?: number
  base_on_description?: string
  count: number
  provider?: string
  model_name?: string
}

export const TestCaseGenerateModal: React.FC<TestCaseGenerateModalProps> = ({
  open,
  projectId,
  onClose
}) => {
  const { t } = useTranslation(["settings", "common"])
  const [form] = Form.useForm<FormValues>()
  const queryClient = useQueryClient()
  const modelTarget = useStudioModelTarget(open, form)

  // Fetch prompts for selection
  const { data: promptsResponse } = useQuery({
    queryKey: ["prompt-studio", "prompts", projectId],
    queryFn: () => listPrompts(projectId, { per_page: 100 }),
    enabled: open && projectId !== null
  })

  const prompts: Prompt[] = (promptsResponse as any)?.data?.data ?? []

  // Generate mutation
  const generateMutation = useMutation({
    mutationFn: (payload: GenerateTestCasesPayload) =>
      generateTestCases(payload),
    onSuccess: (response) => {
      queryClient.invalidateQueries({
        queryKey: ["prompt-studio", "test-cases", projectId]
      })
      const count = (response as any)?.data?.data?.length ?? 0
      notification.success({
        message: t("managePrompts.studio.testCases.generateSuccess", {
          defaultValue: "Generated {{count}} test cases",
          count
        })
      })
      onClose()
    },
    onError: (error: any) => {
      notification.error({
        message: t("common:error.label", { defaultValue: "Error" }),
        description: error?.message || t("common:unknownError")
      })
    }
  })

  const handleSubmit = (values: FormValues) => {
    const selectedPrompt = prompts.find((p) => p.id === values.prompt_id)
    const description =
      values.base_on_description?.trim() ||
      (selectedPrompt
        ? [
            selectedPrompt.name,
            selectedPrompt.system_prompt,
            selectedPrompt.user_prompt
          ]
            .filter(Boolean)
            .join("\n")
            .slice(0, 2000)
        : undefined)
    const payload: GenerateTestCasesPayload = {
      project_id: projectId,
      prompt_id: values.prompt_id,
      num_cases: values.count,
      base_on_description: description,
      provider: values.provider || modelTarget.provider,
      model: values.model_name || modelTarget.model
    }
    generateMutation.mutate(payload)
  }

  return (
    <Modal
      open={open}
      onCancel={onClose}
      title={
        <span className="flex items-center gap-2">
          <Sparkles className="size-5" />
          {t("managePrompts.studio.testCases.generateTitle", {
            defaultValue: "Generate Test Cases"
          })}
        </span>
      }
      footer={null}
      destroyOnHidden
    >
      <div className="mt-4 space-y-4">
        <DsAlert
          variant="info"
          title={t("managePrompts.studio.testCases.generateInfo", {
            defaultValue:
              "Use AI to automatically generate test cases based on your prompt structure."
          })}
        />

        {generateMutation.isPending ? (
          <div className="py-8 flex flex-col items-center">
            <Spin size="large" />
            <p className="mt-4 text-text-muted">
              {t("managePrompts.studio.testCases.generating", {
                defaultValue: "Generating test cases..."
              })}
            </p>
          </div>
        ) : (
          <Form
            form={form}
            layout="vertical"
            onFinish={handleSubmit}
            initialValues={{ count: 5 }}
          >
            <Form.Item
              name="prompt_id"
              label={t("managePrompts.studio.testCases.form.promptReference", {
                defaultValue: "Based on Prompt (optional)"
              })}
              tooltip={t(
                "managePrompts.studio.testCases.form.promptReferenceHelp",
                {
                  defaultValue:
                    "Select a prompt to generate test cases that match its input structure."
                }
              )}
            >
              <Select
                placeholder={t(
                  "managePrompts.studio.testCases.form.selectPrompt",
                  {
                    defaultValue: "Select a prompt..."
                  }
                )}
                allowClear
                options={prompts.map((p) => ({
                  label: p.name,
                  value: p.id
                }))}
              />
            </Form.Item>

            <Form.Item
              name="base_on_description"
              label={t("managePrompts.studio.testCases.form.description", {
                defaultValue: "Scenario / Task Description (optional when prompt selected)"
              })}
            >
              <Input.TextArea
                rows={2}
                placeholder={t(
                  "managePrompts.studio.testCases.form.descriptionPlaceholder",
                  {
                    defaultValue:
                      "Describe the kinds of inputs and edge cases to generate..."
                  }
                )}
              />
            </Form.Item>

            <Form.Item
              name="count"
              label={t("managePrompts.studio.testCases.form.count", {
                defaultValue: "Number of Test Cases"
              })}
              rules={[
                {
                  required: true,
                  message: t(
                    "managePrompts.studio.testCases.form.countRequired",
                    {
                      defaultValue: "Please specify how many test cases to generate"
                    }
                  )
                }
              ]}
            >
              <InputNumber min={1} max={50} style={{ width: "100%" }} />
            </Form.Item>

            <StudioModelTargetFields target={modelTarget} />

            <div className="flex justify-end gap-2 mt-6">
              <Button type="secondary" onClick={onClose}>
                {t("common:cancel", { defaultValue: "Cancel" })}
              </Button>
              <Button type="primary" htmlType="submit">
                <Sparkles className="size-4 mr-1" />
                {t("managePrompts.studio.testCases.generateBtn", {
                  defaultValue: "Generate"
                })}
              </Button>
            </div>
          </Form>
        )}
      </div>
    </Modal>
  )
}
