// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { tldwClient } from "@/services/tldw/TldwApiClient"
import { DocumentGeneratorDrawer } from "../DocumentGeneratorDrawer"

vi.mock("react-i18next", () => {
  const t = (
    key: string,
    fallback?: string | { defaultValue?: string },
    values: Record<string, unknown> = {}
  ) => {
    const label = typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
    return label.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values[name] ?? ""))
  }
  return { useTranslation: () => ({ t }) }
})

vi.mock("@tanstack/react-query", async (original) => {
  const actual = await original<typeof import("@tanstack/react-query")>()
  const queryClient = new actual.QueryClient()
  return {
    ...actual,
    useQueryClient: () => queryClient,
    useQuery: () => ({ data: [] })
  }
})

vi.mock("@/services/tldw-server", () => ({
  fetchChatModels: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(),
    listChatDocuments: vi.fn(),
    generateChatDocument: vi.fn(),
    getChatDocumentJob: vi.fn()
  }
}))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (selector: (state: { mode: string }) => string) =>
    selector({ mode: "standard" })
}))

const capabilitiesState = vi.hoisted(() => ({
  hasChatDocuments: false
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: capabilitiesState
  })
}))

vi.mock("antd", () => {
  const FormComponent: React.FC<{ children?: React.ReactNode }> & {
    useForm: () => Array<{
      setFieldsValue: ReturnType<typeof vi.fn>
      validateFields: ReturnType<typeof vi.fn>
    }>
    Item: React.FC<{ children?: React.ReactNode }>
  } = ({ children }) => (
    <form>{children}</form>
  )
  FormComponent.useForm = () => [
    {
      setFieldsValue: vi.fn(),
      validateFields: vi.fn()
    }
  ]
  FormComponent.Item = ({ children }) => <div>{children}</div>

  const InputComponent: React.FC<React.InputHTMLAttributes<HTMLInputElement>> & {
    TextArea: React.FC<React.TextareaHTMLAttributes<HTMLTextAreaElement>>
  } = (props) => <input {...props} />
  InputComponent.TextArea = (props) => <textarea {...props} />

  return {
    Alert: ({ title }: { title?: React.ReactNode }) => <div>{title}</div>,
    Button: ({
      children,
      loading: _loading,
      danger: _danger,
      ...props
    }: React.ButtonHTMLAttributes<HTMLButtonElement> & { loading?: boolean; danger?: boolean }) => (
      <button type="button" {...props}>
        {children}
      </button>
    ),
    Drawer: ({
      children,
      open
    }: {
      children?: React.ReactNode
      open?: boolean
    }) => (open ? <div>{children}</div> : null),
    Form: FormComponent,
    Input: InputComponent,
    InputNumber: (props: React.InputHTMLAttributes<HTMLInputElement>) => (
      <input {...props} />
    ),
    Modal: Object.assign(
      ({
        children,
        open
      }: {
        children?: React.ReactNode
        open?: boolean
      }) => (open ? <div>{children}</div> : null),
      { confirm: vi.fn() }
    ),
    Select: () => <select />,
    Switch: () => <input type="checkbox" />,
    Tag: ({ children }: { children?: React.ReactNode }) => <span>{children}</span>,
    Tooltip: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
    message: {
      error: vi.fn(),
      success: vi.fn()
    }
  }
})

vi.mock("../Markdown", () => ({
  default: () => null
}))

describe("DocumentGeneratorDrawer design-system roles", () => {
  it("renders availability recovery and drawer actions through shared primitives", () => {
    capabilitiesState.hasChatDocuments = false

    render(
      <DocumentGeneratorDrawer
        open
        onClose={() => undefined}
        conversationId={null}
      />
    )

    expect(screen.getByTestId("document-generator-capability-alert")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(screen.getByTestId("document-generator-capability-alert")).toHaveAttribute(
      "role",
      "status"
    )
    expect(screen.getByTestId("document-generator-capability-alert")).toHaveAttribute(
      "aria-live",
      "polite"
    )
    expect(
      screen.getByText("Document generation is not available on this server.")
    ).toBeInTheDocument()
    expect(screen.getByTestId("document-generator-conversation-alert")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(screen.getByTestId("document-generator-conversation-alert")).toHaveAttribute(
      "role",
      "status"
    )
    expect(screen.getByTestId("document-generator-conversation-alert")).toHaveAttribute(
      "aria-live",
      "polite"
    )
    expect(
      screen.getByText("Start a server-backed chat to generate documents.")
    ).toBeInTheDocument()

    const footer = screen.getByTestId("document-generator-drawer-footer")
    expect(footer).toHaveAttribute("data-ds-component", "ModalFooter")
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Refresh" })).toBeDisabled()
    expect(screen.getByText("Source")).toHaveClass("text-label")
    expect(screen.getByText("No active conversation yet.").closest(".text-caption")).toBeInTheDocument()
    expect(screen.getByText("No documents yet.").closest(".text-caption")).toBeInTheDocument()
  })

  it("uses shared type roles for documents, generation jobs, and the preview", async () => {
    capabilitiesState.hasChatDocuments = true
    const title = "Status update from LongUnbrokenDocumentNameForNarrowDrawerLayout"
    const jobId = "job_01JEMPDVC5Y7M3E9TLDWDOCUMENTGENERATION"
    vi.mocked(tldwClient.listChatDocuments).mockResolvedValue({
      documents: [{ id: 1, title, document_type: "summary" }]
    })
    vi.mocked(tldwClient.generateChatDocument).mockResolvedValue({
      job_id: jobId,
      status: "pending",
      document_type: "summary"
    })
    vi.mocked(tldwClient.getChatDocumentJob).mockResolvedValue({
      status: "failed",
      progress_percentage: 42,
      error_message: "The selected provider could not generate the document."
    })

    render(
      <DocumentGeneratorDrawer
        open
        onClose={() => undefined}
        conversationId="123"
        defaultModel="example-model"
        seedMessageId="456"
      />
    )

    const documentTitle = await screen.findByText(title)
    fireEvent.change(screen.getByPlaceholderText("Provider name"), {
      target: { value: "example-provider" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Generate" }))

    const jobIdentifier = await screen.findByText(jobId)
    const jobCard = within(jobIdentifier.closest<HTMLElement>(".rounded-md")!)
    fireEvent.click(jobCard.getByRole("button", { name: "Refresh" }))
    const jobError = await jobCard.findByText("The selected provider could not generate the document.")

    fireEvent.click(screen.getByRole("button", { name: "View" }))
    const previewNotice = screen.getByText("No content available.")

    expect(screen.getByText("Message 456").closest(".text-caption")).toBeInTheDocument()
    expect(screen.getByText("Generated documents")).toHaveClass("text-label")
    expect(documentTitle).toHaveClass("text-body")
    expect(screen.getByText("Generation jobs")).toHaveClass("text-label")
    expect(jobIdentifier.closest(".text-caption")).toBeInTheDocument()
    expect(jobCard.getByText("42% complete").closest(".text-caption")).toBeInTheDocument()
    expect(jobError.closest(".text-caption")).toBeInTheDocument()
    expect(previewNotice).toHaveClass("text-body")
  })
})
