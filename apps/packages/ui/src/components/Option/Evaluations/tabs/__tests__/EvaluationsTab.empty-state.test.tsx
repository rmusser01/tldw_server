import { fireEvent, render, screen } from "@testing-library/react"
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import userEvent from "@testing-library/user-event"
import { EvaluationsTab } from "../EvaluationsTab"

const listItems: { id: string; name: string }[] = []

const storeState = {
  selectedEvalId: null as string | null,
  setActiveTab: vi.fn(),
  setSelectedEvalId: vi.fn(),
  setSelectedRunId: vi.fn(),
  editingEvalId: null as string | null,
  setEditingEvalId: vi.fn(),
  createEvalOpen: false,
  openCreateEval: vi.fn(),
  closeCreateEval: vi.fn(),
  evalSpecText: "",
  setEvalSpecText: vi.fn(),
  evalSpecError: null as string | null,
  setEvalSpecError: vi.fn(),
  inlineDatasetEnabled: false,
  setInlineDatasetEnabled: vi.fn(),
  inlineDatasetText: "",
  setInlineDatasetText: vi.fn(),
  evalIdempotencyKey: "idem-1",
  regenerateEvalIdempotencyKey: vi.fn()
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            id?: string
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue.replace("{{id}}", defaultValueOrOptions.id ?? "")
      return key
    }
  })
}))

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({
    invalidateQueries: vi.fn()
  })
}))

vi.mock("../../hooks/useEvaluations", () => ({
  useEvaluationsList: () => ({
    data: { data: { data: listItems } },
    isLoading: false,
    isError: false
  }),
  useEvaluationDetail: () => ({
    data: null,
    isLoading: false,
    isError: false
  }),
  useCreateEvaluation: () => ({
    mutateAsync: vi.fn(),
    isPending: false
  }),
  useUpdateEvaluation: () => ({
    mutateAsync: vi.fn(),
    isPending: false
  }),
  useDeleteEvaluation: () => ({
    mutateAsync: vi.fn(),
    isPending: false
  }),
  useEvaluationDefaults: () => ({
    data: undefined
  }),
  getDefaultEvalSpecForType: () => ({})
}))

vi.mock("../../hooks/useDatasets", () => ({
  useWizardDatasetOptions: () => ({ datasets: [], loading: false })
}))

vi.mock("@/store/evaluations", () => ({
  useEvaluationsStore: (selector: (state: typeof storeState) => unknown) =>
    selector(storeState)
}))

vi.mock("../../components", async () => ({
  CopyButton: (await import("../../components/CopyButton")).CopyButton,
  CreateEvaluationWizard: () => <div data-testid="create-eval-wizard" />
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

describe("EvaluationsTab empty-state guardrails", () => {
  const originalMatchMedia = window.matchMedia

  beforeAll(() => {
    if (typeof window.matchMedia !== "function") {
      Object.defineProperty(window, "matchMedia", {
        writable: true,
        value: vi.fn().mockImplementation((query: string) => ({
          matches: false,
          media: query,
          onchange: null,
          addListener: vi.fn(),
          removeListener: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          dispatchEvent: vi.fn()
        }))
      })
    }
  })

  afterAll(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: originalMatchMedia
    })
  })

  beforeEach(() => {
    vi.clearAllMocks()
    listItems.length = 0
    storeState.selectedEvalId = null
    storeState.createEvalOpen = false
  })

  it("selects by keyboard while copying an ID leaves the current evaluation open", async () => {
    const user = userEvent.setup()
    const clipboard = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue(undefined)
    listItems.push({ id: "ev-1", name: "First evaluation" }, { id: "ev-2", name: "Second evaluation" })
    render(<EvaluationsTab />)
    const select = screen.getByRole("button", { name: "First evaluation" })
    select.focus()
    await user.keyboard("{Enter}")
    expect(storeState.setSelectedEvalId.mock.calls).toEqual([["ev-1"]])
    expect(clipboard).not.toHaveBeenCalled()
    const copy = screen.getByRole("button", { name: /copy.*ev-2/i })
    copy.focus()
    await user.keyboard(" ")
    expect(clipboard).toHaveBeenCalledWith("ev-2")
    expect(storeState.setSelectedEvalId.mock.calls).toEqual([["ev-1"]])
  })

  it("keeps the clean empty state and disabled edit/delete affordances", () => {
    render(<EvaluationsTab />)

    expect(
      screen.getByText("No evaluations yet. Start with Recipes for guided setup, or create a custom evaluation.")
    ).toBeInTheDocument()
    expect(
      screen.getByText("Select an evaluation to inspect its spec.")
    ).toBeInTheDocument()

    expect(screen.getByRole("button", { name: "New evaluation" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Edit" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Delete" })).toBeDisabled()
  })

  it("offers a direct recovery path back to the recipe-first workflow", () => {
    render(<EvaluationsTab />)

    fireEvent.click(screen.getByRole("button", { name: "Open Recipes" }))

    expect(storeState.setActiveTab).toHaveBeenCalledWith("recipes")
  })
})
