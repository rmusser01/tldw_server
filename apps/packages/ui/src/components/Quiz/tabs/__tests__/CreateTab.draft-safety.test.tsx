import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import {
  expectInsideDesignSystemAlert,
  expectInsideDesignSystemAlertAsync
} from "@/test-utils/designSystemAlert"
import { CreateTab } from "../CreateTab"
import { useCreateQuestionMutation, useCreateQuizMutation } from "../../hooks"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      const defaultValue = defaultValueOrOptions?.defaultValue
      return typeof defaultValue === "string" ? defaultValue : key
    }
  })
}))

vi.mock("../../hooks", () => ({
  useCreateQuizMutation: vi.fn(),
  useCreateQuestionMutation: vi.fn(),
  useCreateOsceStationMutation: vi.fn(() => ({ mutateAsync: vi.fn(), isPending: false })),
  useUpdateOsceStationMutation: vi.fn(() => ({ mutateAsync: vi.fn(), isPending: false }))
}))

describe("CreateTab draft safety", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()

    if (!(globalThis.crypto as Crypto | undefined)?.randomUUID) {
      Object.defineProperty(globalThis, "crypto", {
        value: {
          randomUUID: () => "draft-question-id"
        },
        configurable: true
      })
    }

    vi.mocked(useCreateQuizMutation).mockReturnValue({
      mutateAsync: vi.fn(async () => ({ id: 900 })),
      isPending: false
    } as any)

    vi.mocked(useCreateQuestionMutation).mockReturnValue({
      mutateAsync: vi.fn(async () => undefined),
      isPending: false
    } as any)
  })

  it("offers draft recovery and restores draft state", async () => {
    window.localStorage.setItem(
      "quiz-create-draft-v1",
      JSON.stringify({
        name: "Recovered Quiz",
        description: "Recovered description",
        timeLimit: 15,
        passingScore: 80,
        questions: [
          {
            key: "restored-question",
            question_type: "multiple_choice",
            question_text: "Recovered question?",
            options: ["A", "B", "C", "D"],
            correct_answer: 1,
            explanation: "Recovered explanation"
          }
        ],
        updatedAt: Date.now()
      })
    )

    render(<CreateTab onNavigateToTake={() => {}} />)

    const notice = expectInsideDesignSystemAlert("Saved draft found")
    expect(notice).toHaveAttribute("role", "alert")
    expect(notice).toHaveTextContent("Restore your previous Create Quiz draft?")
    fireEvent.click(within(notice).getByRole("button", { name: "Restore" }))

    await waitFor(() => {
      expect(screen.getByDisplayValue("Recovered Quiz")).toBeInTheDocument()
    })
    expect(screen.getByText(/Questions/)).toHaveTextContent("(1)")
    expect(screen.getByDisplayValue("Recovered question?")).toBeInTheDocument()
  }, 15000)

  it("discards the saved draft without restoring it into the form", () => {
    const key = "quiz-create-draft-v1"
    const draft = JSON.stringify({ name: "Discarded Quiz", questions: [], updatedAt: Date.now() })
    window.localStorage.setItem(key, draft)

    render(<CreateTab onNavigateToTake={() => {}} />)

    const notice = expectInsideDesignSystemAlert("Saved draft found")
    // Simulate a save from another tab after the recovery prompt opens.
    window.localStorage.setItem(key, draft)
    expect(window.localStorage.getItem(key)).toBe(draft)
    fireEvent.click(within(notice).getByRole("button", { name: "Discard" }))

    expect(notice).not.toBeInTheDocument()
    expect(screen.getByLabelText("Quiz Name")).toHaveValue("")
    expect(window.localStorage.getItem(key)).toBeNull()
  })

  it("remembers dismissal of the Create Quiz orientation across mounts", () => {
    const first = render(<CreateTab onNavigateToTake={() => {}} />)

    const orientation = expectInsideDesignSystemAlert("Create a Quiz")
    expect(orientation).toHaveAttribute("role", "alert")
    expect(orientation).toHaveTextContent("Tip: start with 5 to 10 questions.")
    fireEvent.click(within(orientation).getByRole("button", { name: "Close" }))
    expect(orientation).not.toBeInTheDocument()

    first.unmount()
    render(<CreateTab onNavigateToTake={() => {}} />)

    expect(screen.queryByTestId("quiz-create-orientation")).not.toBeInTheDocument()
  })

  it("discards persisted and pending question drafts when switching to OSCE", async () => {
    window.localStorage.setItem(
      "quiz-create-draft-v1",
      JSON.stringify({
        name: "Recovered Quiz",
        description: "Recovered description",
        timeLimit: 15,
        passingScore: 80,
        questions: [{
          key: "discarded-question",
          question_type: "multiple_choice",
          question_text: "Do not restore me",
          options: ["A", "B"],
          correct_answer: 0,
          explanation: ""
        }],
        updatedAt: Date.now()
      })
    )
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true)
    const firstRender = render(<CreateTab onNavigateToTake={() => {}} />)
    expect(screen.getByText("Saved draft found")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("radio", { name: "OSCE" }))

    expect(confirmSpy).toHaveBeenCalledWith(
      "Switch activity type and discard the current activity content?"
    )
    expect(window.localStorage.getItem("quiz-create-draft-v1")).toBeNull()
    expect(screen.queryByText("Saved draft found")).not.toBeInTheDocument()

    firstRender.unmount()
    render(<CreateTab onNavigateToTake={() => {}} />)
    expect(screen.queryByText("Saved draft found")).not.toBeInTheDocument()
    expect(screen.queryByDisplayValue("Do not restore me")).not.toBeInTheDocument()
  })

  it("signals dirty state and blocks browser unload while dirty", () => {
    const onDirtyStateChange = vi.fn()

    render(
      <CreateTab
        onNavigateToTake={() => {}}
        onDirtyStateChange={onDirtyStateChange}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: /Add Your First Question/i }))

    expect(onDirtyStateChange).toHaveBeenCalledWith(true)

    const event = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(event)

    expect(event.defaultPrevented).toBe(true)
  })

  it("dismisses an autosave storage warning for the current mount only", async () => {
    const text = "Draft autosave unavailable: your progress will not be preserved if you leave."
    const setItem = Storage.prototype.setItem
    const setItemSpy = vi
      .spyOn(Storage.prototype, "setItem")
      .mockImplementation(function (this: Storage, key, value) {
        if (key === "quiz-create-draft-v1") {
          throw new Error("storage unavailable")
        }
        setItem.call(this, key, value)
      })

    try {
      const first = render(<CreateTab onNavigateToTake={() => {}} />)
      fireEvent.click(screen.getByRole("button", { name: /Add Your First Question/i }))
      const warning = await expectInsideDesignSystemAlertAsync(text)
      expect(warning).toHaveAttribute("role", "alert")
      fireEvent.click(within(warning).getByRole("button", { name: "Close" }))
      expect(warning).not.toBeInTheDocument()
      expect(screen.getByTestId("quiz-create-orientation")).toBeInTheDocument()

      first.unmount()
      render(<CreateTab onNavigateToTake={() => {}} />)
      fireEvent.click(screen.getByRole("button", { name: /Add Your First Question/i }))
      expect(await expectInsideDesignSystemAlertAsync(text)).toHaveAttribute("role", "alert")
    } finally {
      setItemSpy.mockRestore()
    }
  })
})
