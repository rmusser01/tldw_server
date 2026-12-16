// @vitest-environment jsdom
import React from "react"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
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
    getChatDocumentJob: vi.fn(),
    cancelChatDocumentJob: vi.fn()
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
      error_message: "private provider trace"
    })

    render(
      <DocumentGeneratorDrawer
        open
        onClose={() => undefined}
        conversationId="123"
        defaultModel="example-model"
        seedMessageId="456"
      />, { wrapper: LiveAnnouncer }
    )

    const documentTitle = await screen.findByText(title)
    fireEvent.change(screen.getByPlaceholderText("Provider name"), {
      target: { value: "example-provider" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Generate" }))

    const jobIdentifier = await screen.findByText(jobId)
    const jobCard = within(jobIdentifier.closest<HTMLElement>(".rounded-md")!)
    fireEvent.click(jobCard.getByRole("button", { name: "Refresh" }))
    const jobError = await jobCard.findByText("Could not generate the document. Try again.")
    expect(screen.queryByText(/private provider trace/)).not.toBeInTheDocument()
    const errors = screen.getByTestId("live-announcer-assertive")
    await waitFor(() => expect(errors).toHaveTextContent(jobError.textContent!))
    expect(errors.children).toHaveLength(1)
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Document generation queued.")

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

it("announces completion once and discards an in-flight job after a chat change", async () => {
  capabilitiesState.hasChatDocuments = true
  const client = vi.mocked(tldwClient)
  client.listChatDocuments.mockClear().mockResolvedValue({ documents: [] })
  client.generateChatDocument.mockResolvedValueOnce({ job_id: "first", status: "pending" })
    .mockResolvedValueOnce({ job_id: "second", status: "pending" })
  client.getChatDocumentJob.mockClear().mockResolvedValueOnce({ status: "completed" })
  const drawer = (id: string) => (
    <DocumentGeneratorDrawer open conversationId={id} defaultModel="example" onClose={() => {}} />
  )
  const view = render(drawer("a"), { wrapper: LiveAnnouncer })
  fireEvent.change(screen.getByPlaceholderText("Provider name"), { target: { value: "provider" } })
  const generate = () => fireEvent.click(screen.getByRole("button", { name: "Generate" }))
  const refresh = async (id: string) => {
    const card = (await screen.findByText(id)).closest<HTMLElement>(".rounded-md")!
    fireEvent.click(within(card).getByRole("button", { name: "Refresh" }))
  }
  generate()
  await refresh("first")
  const polite = screen.getByTestId("live-announcer-polite")
  await waitFor(() => expect(polite).toHaveTextContent("Document generated."))
  await waitFor(() => expect(client.listChatDocuments).toHaveBeenCalledTimes(2))
  let finish!: (response: unknown) => void
  client.getChatDocumentJob.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
  generate()
  await refresh("second")
  await waitFor(() => expect(client.getChatDocumentJob).toHaveBeenCalledWith("second"))
  expect(client.getChatDocumentJob).toHaveBeenCalledTimes(2)
  view.rerender(drawer("b"))
  await act(async () => finish({ status: "failed", error_message: "private error" }))
  expect(screen.queryByText("second")).not.toBeInTheDocument()
  expect(screen.getByTestId("live-announcer-assertive")).toBeEmptyDOMElement()
  expect(Array.from(polite.children, el => el.textContent)).toEqual([
    "Document generation queued.", "Document generated.", "Document generation queued."
  ])
})

it("keeps a cancellation when an older job refresh returns late", async () => {
  capabilitiesState.hasChatDocuments = true
  const client = vi.mocked(tldwClient)
  client.listChatDocuments.mockClear().mockResolvedValue({ documents: [] })
  client.generateChatDocument.mockResolvedValueOnce({ job_id: "pending-job", status: "pending" })
  let finish!: (response: unknown) => void
  client.getChatDocumentJob.mockClear().mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
  render(<DocumentGeneratorDrawer open onClose={() => {}} conversationId="a" defaultModel="example" />,
    { wrapper: LiveAnnouncer })
  fireEvent.change(screen.getByPlaceholderText("Provider name"), { target: { value: "provider" } })
  fireEvent.click(screen.getByRole("button", { name: "Generate" }))
  const card = within((await screen.findByText("pending-job")).closest<HTMLElement>(".rounded-md")!)
  fireEvent.click(card.getByRole("button", { name: "Refresh" }))
  await waitFor(() => expect(client.getChatDocumentJob).toHaveBeenCalledWith("pending-job"))
  fireEvent.click(card.getByRole("button", { name: "Cancel" }))
  await card.findByText("cancelled")
  await act(async () => finish({ status: "completed" }))
  expect(card.getByText("cancelled")).toBeInTheDocument()
  expect(client.listChatDocuments).toHaveBeenCalledTimes(1)
  expect(Array.from(screen.getByTestId("live-announcer-polite").children, el => el.textContent))
    .toEqual(["Document generation queued.", "Job cancelled."])
})
