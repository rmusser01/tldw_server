import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { TutorialRun } from "@/store/tutorials"
import { TutorialPrompt } from "../TutorialPrompt"
import { useStoreMessageOption } from "@/store/option"
import {
  HistorySelectionContext,
  type HistorySelectionController
} from "@/hooks/chat/useHistorySelection"

const infoMock = vi.fn()
const destroyMock = vi.fn()
const markPromptSeenMock = vi.fn()
const startTutorialMock = vi.fn()

const tutorialStoreState = {
  completedTutorials: [] as string[],
  hasSeenPromptForPage: vi.fn(() => false),
  markPromptSeen: markPromptSeenMock,
  startTutorial: startTutorialMock,
  isHelpModalOpen: false,
  activeTutorialId: null as string | null,
  activeRun: null as TutorialRun | null
}

type TutorialRouteOptions = {
  completedTutorialIds?: readonly string[]
}

const getPrimaryTutorialForRouteMock = vi.fn<
  (
    route: string,
    options?: TutorialRouteOptions
  ) => {
    id: string
    labelKey: string
    labelFallback: string
    descriptionKey: string
    descriptionFallback: string
    requireFirstTargetForPrompt?: boolean
    promptTarget?: string
    steps?: { target: string }[]
  }
>(() => ({
  id: "playground-basics",
  labelKey: "tutorials:playground.basics.label",
  labelFallback: "Chat Basics",
  descriptionKey: "tutorials:playground.basics.description",
  descriptionFallback: "Start a conversation"
}))

let capturedNavigate: ReturnType<typeof useNavigate> | null = null

const NavigatorBridge = () => {
  capturedNavigate = useNavigate()
  return null
}

const translate = (
  _key: string,
  fallback?: string | { defaultValue?: string }
) => (typeof fallback === "string" ? fallback : fallback?.defaultValue ?? _key)
const notificationApi = { info: infoMock, destroy: destroyMock }
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: translate }) }))

vi.mock("antd", () => ({
  ConfigProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
  theme: { useToken: () => ({ token: { zIndexPopupBase: 1000 } }) },
  notification: {
    useNotification: () => [
      notificationApi,
      <div key="tutorial-prompt-holder" data-testid="tutorial-prompt-holder" />
    ]
  },
  Button: ({
    children,
    ...props
  }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
    <button type="button" {...props}>
      {children}
    </button>
  ),
  Space: ({ children }: { children: React.ReactNode }) => <div>{children}</div>
}))

vi.mock("@/store/tutorials", () => ({
  useTutorialStore: Object.assign(
    (selector: (state: typeof tutorialStoreState) => unknown) =>
      selector(tutorialStoreState),
    { getState: () => tutorialStoreState }
  )
}))

vi.mock("@/tutorials", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/tutorials")>()),
  getPrimaryTutorialForRoute: (route: string, options?: TutorialRouteOptions) =>
    getPrimaryTutorialForRouteMock(route, options)
}))

describe("TutorialPrompt behavior", () => {
  it.each(["dismiss", "close", "unmount", "page navigation"])(
    "an old notification Start refuses %s",
    (boundary) => {
      const mounted = render(
        <MemoryRouter initialEntries={["/chat"]}>
          <NavigatorBridge />
          <TutorialPrompt />
        </MemoryRouter>
      )
      act(() => vi.advanceTimersByTime(2000))
      const notification = infoMock.mock.calls[0][0]
      const originalStart = notification.actions.props.children[1].props
        .onClick as () => void
      if (boundary === "dismiss")
        act(() => notification.actions.props.children[0].props.onClick())
      else if (boundary === "close") act(() => notification.onClose())
      else if (boundary === "unmount") mounted.unmount()
      else act(() => capturedNavigate?.("/media"))
      act(originalStart)
      expect(startTutorialMock).not.toHaveBeenCalled()
    }
  )

  it.each(["before delay", "after display"])(
    "unchanged source rerender %s retains one prompt",
    (timing) => {
      const content = () => (
        <MemoryRouter initialEntries={["/chat"]}>
          <TutorialPrompt />
        </MemoryRouter>
      )
      const mounted = render(content())
      if (timing === "after display") act(() => vi.advanceTimersByTime(2000))
      mounted.rerender(content())
      act(() => vi.advanceTimersByTime(2000))
      expect(infoMock).toHaveBeenCalledOnce()
      expect(destroyMock).not.toHaveBeenCalled()
    }
  )

  // Review of #3119: the prompt is about the page, so a chat change on the
  // same page (switching chats, New chat, a restored session) must not leave
  // it on screen with a Start that silently does nothing.
  it.each(["chat switch", "New", "H1"])(
    "a visible prompt's Start still starts the tour after a %s on the same page",
    (boundary) => {
      let epoch = 1
      const selection = {
        fence: () => {
          const captured = epoch
          return () => captured === epoch
        }
      } as unknown as HistorySelectionController
      render(
        <MemoryRouter initialEntries={["/chat"]}>
          <HistorySelectionContext.Provider value={selection}>
            <NavigatorBridge />
            <TutorialPrompt />
          </HistorySelectionContext.Provider>
        </MemoryRouter>
      )
      act(() => vi.advanceTimersByTime(2000))
      const original = infoMock.mock.calls[0][0].actions
      if (boundary === "chat switch")
        act(() => {
          capturedNavigate?.("/chat?chat=chat-x")
          useStoreMessageOption.getState().setServerChatId("chat-x")
        })
      else if (boundary === "New")
        act(() => useStoreMessageOption.getState().startNewChatDraft())
      else epoch++
      render(original)
      fireEvent.click(screen.getByRole("button", { name: "Start tour" }))
      expect(startTutorialMock).toHaveBeenCalledOnce()
      expect(destroyMock).toHaveBeenCalledWith("tutorial-prompt-global")
      expect(markPromptSeenMock).toHaveBeenCalledWith("/chat")
    }
  )

  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    tutorialStoreState.hasSeenPromptForPage.mockReturnValue(false)
    tutorialStoreState.completedTutorials = []
    tutorialStoreState.isHelpModalOpen = false
    tutorialStoreState.activeTutorialId = null
    tutorialStoreState.activeRun = null
    startTutorialMock.mockImplementation((_id, focusReturn) => {
      tutorialStoreState.activeRun = { id: 1, focusReturn }
    })
    capturedNavigate = null
  })

  afterEach(() => {
    startTutorialMock.mock.calls.forEach((call) => call[1]?.dispose?.())
    vi.useRealTimers()
  })

  it("waits for an open modal to close before offering its walkthrough", async () => {
    const content = (open: boolean) => (
      <MemoryRouter initialEntries={["/chat"]}>
        <TutorialPrompt />
        <div hidden={!open}>
          <div role="dialog" aria-modal="true">MCP tool settings</div>
        </div>
      </MemoryRouter>
    )
    const view = render(content(true))

    act(() => vi.advanceTimersByTime(2000))
    expect(infoMock).not.toHaveBeenCalled()
    expect(markPromptSeenMock).not.toHaveBeenCalled()

    await act(async () => view.rerender(content(false)))
    expect(infoMock).toHaveBeenCalledOnce()
  })

  it.each(["before", "after"])(
    "keeps the walkthrough available if the model picker opens %s the prompt",
    async (when) => {
      const content = (open: boolean) => (
        <MemoryRouter initialEntries={["/chat"]}>
          <TutorialPrompt />
          <button
            aria-expanded={open}
            data-tutorial-prompt-blocker
            type="button"
          >
            Choose a model
          </button>
        </MemoryRouter>
      )
      const view = render(content(when === "before"))
      act(() => vi.advanceTimersByTime(2000))
      const firstPrompt = infoMock.mock.calls[0]?.[0]

      if (when === "before") {
        expect(firstPrompt).toBeUndefined()
      } else {
        expect(firstPrompt).toBeDefined()
        await act(async () => view.rerender(content(true)))
        expect(destroyMock).toHaveBeenCalledWith("tutorial-prompt-global")
        await act(async () =>
          firstPrompt.actions.props.children[1].props.onClick()
        )
        expect(startTutorialMock).not.toHaveBeenCalled()
      }

      await act(async () => view.rerender(content(false)))
      expect(infoMock).toHaveBeenCalledTimes(when === "before" ? 1 : 2)
      // Ant Design can call the old close handler after a replacement appears.
      act(() => firstPrompt?.onClose())
      expect(markPromptSeenMock).not.toHaveBeenCalled()
      const restoredPrompt = infoMock.mock.calls.at(-1)![0]
      act(() => restoredPrompt.actions.props.children[1].props.onClick())
      expect(startTutorialMock).toHaveBeenCalledOnce()
      expect(markPromptSeenMock).toHaveBeenCalledWith("/chat")
    }
  )

  it("keeps a fixed selection action clear until it is removed", async () => {
    const content = (selected: boolean) => (
      <MemoryRouter initialEntries={["/chat"]}>
        <TutorialPrompt />
        {selected && <button data-tutorial-prompt-blocker="active">Report from 12</button>}
      </MemoryRouter>
    )
    const view = render(content(true))
    act(() => vi.advanceTimersByTime(2000))
    expect(infoMock).not.toHaveBeenCalled()
    await act(async () => view.rerender(content(false)))
    expect(infoMock).toHaveBeenCalledOnce()
  })

  it("waits for async page content before offering its walkthrough", async () => {
    getPrimaryTutorialForRouteMock.mockReturnValueOnce({
      id: "test-async-tour",
      labelKey: "tutorials:testAsync",
      labelFallback: "Test tour",
      descriptionKey: "tutorials:testAsyncDescription",
      descriptionFallback: "Review your account",
      requireFirstTargetForPrompt: true,
      steps: [{ target: "#test-async-tour-anchor" }]
    })
    const renderPrompt = (ready: boolean) => (
      <MemoryRouter initialEntries={["/account"]}>
        <TutorialPrompt />
        {ready && <h1 id="test-async-tour-anchor">Account</h1>}
      </MemoryRouter>
    )
    const view = render(renderPrompt(false))
    act(() => vi.advanceTimersByTime(2000))
    expect(infoMock).not.toHaveBeenCalled()
    await act(async () => view.rerender(renderPrompt(true)))
    expect(infoMock).toHaveBeenCalledTimes(1)
  })

  it("waits for its prompt target when it differs from the first step", async () => {
    getPrimaryTutorialForRouteMock.mockReturnValueOnce({
      id: "test-prompt-target-tour",
      labelKey: "tutorials:testPromptTarget",
      labelFallback: "Test tour",
      descriptionKey: "tutorials:testPromptTargetDescription",
      descriptionFallback: "Open a saved item",
      requireFirstTargetForPrompt: true,
      promptTarget: "#test-prompt-row",
      steps: [{ target: "#test-prompt-list" }]
    })
    const renderPrompt = (hasRow: boolean) => (
      <MemoryRouter initialEntries={["/media"]}>
        <TutorialPrompt />
        <div id="test-prompt-list">{hasRow && <div id="test-prompt-row">Item</div>}</div>
      </MemoryRouter>
    )
    const view = render(renderPrompt(false))
    act(() => vi.advanceTimersByTime(2000))
    expect(infoMock).not.toHaveBeenCalled()
    await act(async () => view.rerender(renderPrompt(true)))
    expect(infoMock).toHaveBeenCalledTimes(1)
  })

  it("honors page-owned guides even when the route has a trailing slash", () => {
    render(
      <MemoryRouter initialEntries={["/notes/"]}>
        <TutorialPrompt excludedRoutes={["/notes", "/research-workspace"]} />
      </MemoryRouter>
    )
    act(() => vi.advanceTimersByTime(2000))
    expect(infoMock).not.toHaveBeenCalled()
  })

  it("shows a prompt with a single global notification key", () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <Routes>
          <Route
            path="*"
            element={
              <>
                <NavigatorBridge />
                <TutorialPrompt />
              </>
            }
          />
        </Routes>
      </MemoryRouter>
    )

    act(() => {
      vi.advanceTimersByTime(2000)
    })

    expect(infoMock).toHaveBeenCalledTimes(1)
    expect(infoMock.mock.calls[0][0]?.key).toBe("tutorial-prompt-global")
    expect(infoMock.mock.calls[0][0].description.props.children).toBe("Start a conversation")
  })

  it("passes completed tutorial IDs into tutorial route lookups", () => {
    tutorialStoreState.completedTutorials = ["getting-started"]

    render(
      <MemoryRouter initialEntries={["/knowledge"]}>
        <Routes>
          <Route
            path="*"
            element={
              <>
                <NavigatorBridge />
                <TutorialPrompt />
              </>
            }
          />
        </Routes>
      </MemoryRouter>
    )

    act(() => {
      vi.advanceTimersByTime(2000)
    })

    const expectedOptions = {
      completedTutorialIds: ["getting-started"]
    }
    expect(getPrimaryTutorialForRouteMock).toHaveBeenCalledWith(
      "/knowledge",
      expectedOptions
    )
  })

  it("avoids rapid duplicate prompts across route changes", () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <Routes>
          <Route
            path="*"
            element={
              <>
                <NavigatorBridge />
                <TutorialPrompt />
              </>
            }
          />
        </Routes>
      </MemoryRouter>
    )

    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(infoMock).toHaveBeenCalledTimes(1)

    act(() => {
      capturedNavigate?.("/media")
    })

    expect(destroyMock).toHaveBeenCalledWith("tutorial-prompt-global")

    // Cooldown prevents immediate second prompt spam.
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(infoMock).toHaveBeenCalledTimes(1)

    // After cooldown window, prompt may appear for the new route.
    act(() => {
      vi.advanceTimersByTime(10000)
    })
    expect(infoMock).toHaveBeenCalledTimes(2)
  })

  // XP-05: opening a note writes /notes?note=<id> to the address. A same-page
  // address change before the prompt appears must not cancel it for the rest
  // of the session; it is shown once the page settles.
  it("still shows the prompt once after a same-page address change before it appears", () => {
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <NavigatorBridge />
        <TutorialPrompt />
      </MemoryRouter>
    )

    act(() => {
      vi.advanceTimersByTime(500)
    })
    act(() => {
      capturedNavigate?.("/notes?note=n1")
    })
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(infoMock).toHaveBeenCalledTimes(1)

    act(() => {
      capturedNavigate?.("/notes?note=n2")
    })
    act(() => {
      vi.advanceTimersByTime(15000)
    })
    expect(infoMock).toHaveBeenCalledTimes(1)
  })

  // #3119: opening a note writes /notes?note=<id>. A prompt already on
  // screen stays open through that same-page address change, and its Start
  // still starts the tour.
  it("keeps a visible prompt open through a same-page address change", () => {
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <NavigatorBridge />
        <TutorialPrompt />
      </MemoryRouter>
    )
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(infoMock).toHaveBeenCalledTimes(1)
    const notification = infoMock.mock.calls[0][0]

    act(() => {
      capturedNavigate?.("/notes?note=n1#section")
    })
    expect(destroyMock).not.toHaveBeenCalled()

    act(() => notification.actions.props.children[1].props.onClick())
    expect(startTutorialMock).toHaveBeenCalledOnce()
    expect(markPromptSeenMock).toHaveBeenCalledWith("/notes")
  })
})
