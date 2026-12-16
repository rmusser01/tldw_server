// @vitest-environment jsdom

import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import SharedLayout from "@/components/Layouts/Layout"
import { CommandPaletteHost } from "@/components/Common/CommandPaletteHost"
import type { CommandItem } from "@/components/Common/CommandPalette"
import { useTutorialStore } from "@/store/tutorials"
import WebLayout from "../../../components/layout/WebLayout"

const sidebarState = vi.hoisted(() => ({ persistent: false, mobile: false }))
const promptState = vi.hoisted(() => ({ commands: [] as CommandItem[] }))
const messageState = vi.hoisted(() => ({
  clearChat: vi.fn(), useOCR: false, chatMode: "normal", setChatMode: vi.fn(),
  webSearch: false, setWebSearch: vi.fn()
}))

// Keep both production layouts, nested override effects, palette hosts/renderers,
// shortcut listeners, and help host/store real. Other shell surfaces are unrelated.
vi.mock("antd", () => ({
  message: { error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() },
  Drawer: () => null,
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string | { defaultValue?: string }) =>
    typeof fallback === "string" ? fallback : fallback?.defaultValue || key })
}))
vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({ invalidateQueries: vi.fn() })
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, fallback: unknown) => [fallback]
}))
vi.mock("@/hooks/keyboard/useShortcutConfig", () => ({
  useShortcutConfig: () => ({ shortcuts: {} })
}))
vi.mock("@/components/Option/Prompt/usePromptPaletteCommands", () => ({
  usePromptPaletteCommands: (_query = "", enabled = true) => enabled ? promptState.commands : []
}))
vi.mock("@/hooks/keyboard/useKeyboardShortcuts", () => ({
  isMac: false,
  useChatShortcuts: () => undefined,
  useSidebarShortcuts: () => undefined,
  useQuickChatShortcuts: () => undefined,
  useWebSearchShortcuts: () => undefined,
  useModeNavigationShortcuts: () => undefined
}))
vi.mock("@/hooks/useMessageOption", () => ({ useMessageOption: () => messageState }))
vi.mock("@/store/option", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/store/option")>()
  const state = { ...actual.useStoreMessageOption.getState(), historyId: null, serverChatId: null }
  return { ...actual, useStoreMessageOption: Object.assign((select: (value: typeof state) => unknown) => select(state), {
    getState: () => state, subscribe: () => () => undefined
  }) }
})
vi.mock("@/store/quick-chat", () => ({
  useQuickChatStore: () => ({ isOpen: false, setIsOpen: vi.fn() })
}))
vi.mock("@/hooks/useMigration", () => ({ useMigration: () => ({ isLoading: false }) }))
vi.mock("@/hooks/useStorageMigrations", () => ({ useStorageMigrations: () => undefined }))
vi.mock("@/hooks/useLayoutEffectsOwner", () => ({ useLayoutEffectsOwner: () => false }))
vi.mock("@/hooks/useFeatureFlags", async (importOriginal) => ({
  // Spread the real module so shared help/empty-state components that read
  // other flags (for example COMPARE_MODE) keep working; every flag reads off.
  ...(await importOriginal<typeof import("@/hooks/useFeatureFlags")>()),
  useFeatureFlag: () => [false, () => undefined, true],
  useChatSidebar: () => [sidebarState.persistent]
}))
vi.mock("@/hooks/useMediaQuery", () => ({ useMobile: () => sidebarState.mobile }))
vi.mock("@/hooks/useSetting", () => ({ useSetting: () => [""] }))
vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => undefined }))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionActions: () => ({ checkOnce: vi.fn(async () => undefined) }),
  useConnectionState: () => ({ phase: "connected", isConnected: true, isChecking: false }),
  useConnectionUxState: () => ({ isChecking: false })
}))
vi.mock("@/components/Layouts/Header", () => ({
  Header: ({ onToggleSidebar }: { onToggleSidebar?: () => void }) => (
    <header data-testid="shell-header">
      {onToggleSidebar && <button onClick={onToggleSidebar}>Open sidebar from header</button>}
    </header>
  )
}))
vi.mock("@/components/Option/Sidebar", () => ({ Sidebar: () => null }))
vi.mock("@/components/Common/ChatSidebar", () => ({
  ChatSidebar: ({ collapsed, onToggleCollapse }: {
    collapsed: boolean
    onToggleCollapse: () => void
  }) => (
    <button onClick={onToggleCollapse}>
      {collapsed ? "Expand sidebar rail" : "Collapse sidebar rail"}
    </button>
  )
}))
vi.mock("@/components/Layouts/QuickIngestButton", () => ({ QuickIngestModalHost: () => null }))
vi.mock("@/components/Common/QuickChatHelper", () => ({ QuickChatHelperButton: () => null }))
vi.mock("@/components/Common/NotesDock", () => ({ NotesDockHost: () => null }))
vi.mock("@/components/Common/PersonaBuddy", () => ({
  BuddyShellHost: () => null,
  BuddyShellRenderContextProvider: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))
vi.mock("@/components/Common/Settings/CurrentChatModelSettings", () => ({
  CurrentChatModelSettings: ({ open }: { open: boolean }) =>
    open ? <div data-testid="current-chat-model-settings" /> : null
}))
vi.mock("@/components/Common/Workflow", () => ({ WorkflowIntegrationHost: () => null }))
vi.mock("@/components/Common/confirm-danger", () => ({ useConfirmDanger: () => vi.fn() }))
vi.mock("@/components/Common/BackendRecoveryUiContext", () => ({
  useBackendRecoveryUi: () => ({ fatalBackendRecoveryActive: false })
}))
vi.mock("@web/components/layout/BackendUnavailableModalGate", () => ({ BackendUnavailableModalGate: () => null }))
vi.mock("@web/components/notifications/NotificationLifecycleProvider", () => ({
  NotificationLifecycleProvider: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  useNotificationLifecycle: () => ({ state: "idle", unreadCount: 0, tryAgain: vi.fn() })
}))
vi.mock("@web/components/notifications/NotificationToastBridge", () => ({ NotificationToastBridge: () => null }))
vi.mock("@web/components/notifications/NewSignInBanner", () => ({ NewSignInBanner: () => null }))
vi.mock("@/components/Timeline", () => ({ TimelineModal: () => null }))
vi.mock("@/components/Common/TutorialRunner", () => ({ TutorialRunner: () => null }))
vi.mock("@/components/Common/TutorialPrompt", () => ({ TutorialPrompt: () => null }))
vi.mock("@/components/Common/PageHelpModal", () => ({
  PageHelpModal: () => <div role="dialog" aria-label="Page help">Help</div>
}))

const layouts = [
  { name: "WebLayout", Layout: WebLayout },
  { name: "SharedLayout", Layout: SharedLayout }
]

beforeEach(() => {
  delete (globalThis as typeof globalThis & { __tldwOptionShell?: unknown }).__tldwOptionShell
  promptState.commands = []
  sidebarState.persistent = false
  sidebarState.mobile = false
  useTutorialStore.getState().resetProgress()
  HTMLElement.prototype.scrollIntoView = vi.fn()
})
afterEach(() => {
  cleanup()
  delete (globalThis as typeof globalThis & { __tldwOptionShell?: unknown }).__tldwOptionShell
  vi.restoreAllMocks()
})

for (const { name, Layout } of layouts) {
  describe(`${name} sidebar controls`, () => {
    it("keeps only the rail toggle when the persistent sidebar is on screen", () => {
      sidebarState.persistent = true
      render(<MemoryRouter initialEntries={["/chat"]}><Layout>Chat</Layout></MemoryRouter>)

      const toggleName = /^(Expand|Collapse) sidebar rail$/
      const initialLabel = screen.getByRole("button", { name: toggleName }).textContent
      expect(screen.queryByRole("button", { name: "Open sidebar from header" })).toBeNull()
      fireEvent.click(screen.getByRole("button", { name: toggleName }))
      expect(screen.getByRole("button", { name: toggleName }).textContent).not.toBe(initialLabel)
      expect(screen.queryByRole("button", { name: "Open sidebar from header" })).toBeNull()
    })

    it.each([
      { persistent: true, mobile: true },
      { persistent: false, mobile: false }
    ])("keeps the header opener for a drawer (%j)", ({ persistent, mobile }) => {
      sidebarState.persistent = persistent
      sidebarState.mobile = mobile
      render(<MemoryRouter initialEntries={["/chat"]}><Layout>Chat</Layout></MemoryRouter>)

      expect(screen.getByRole("button", { name: "Open sidebar from header" })).toBeVisible()
    })
  })

  describe(`${name} command palette lifetime`, () => {
    const tree = (hideHeader: boolean, nestedRoute = true) => (
      <MemoryRouter initialEntries={["/"]}>
        <Layout>
          {nestedRoute ? (
            <SharedLayout hideHeader={hideHeader} hideSidebar={hideHeader}>
              <button type="button">Focus before palette</button>
            </SharedLayout>
          ) : <div>Loading route</div>}
        </Layout>
      </MemoryRouter>
    )

    it.each([true, false])("preserves the open palette through nested hideHeader=%s changes", async (initiallyHidden) => {
      const addListener = vi.spyOn(window, "addEventListener")
      const removeListener = vi.spyOn(window, "removeEventListener")
      // Native home loads its nested route after the outer shell registers itself.
      const view = render(tree(false, false))
      view.rerender(tree(initiallyHidden))
      await waitFor(() => expect(Boolean(screen.queryByTestId("shell-header"))).toBe(!initiallyHidden))
      const trigger = screen.getByRole("button", { name: "Focus before palette" })
      trigger.focus()
      fireEvent.keyDown(trigger, { key: "k", ctrlKey: true })
      const input = await screen.findByRole("combobox", { name: "Search commands" })
      await waitFor(() => expect(input).toHaveFocus())
      fireEvent.change(input, { target: { value: "go to settings" } })

      view.rerender(tree(!initiallyHidden))
      await waitFor(() => expect(Boolean(screen.queryByTestId("shell-header"))).toBe(initiallyHidden))
      expect(input.isConnected).toBe(true)
      expect(screen.getByRole("combobox", { name: "Search commands" })).toBe(input)
      expect(input).toHaveValue("go to settings")
      expect(input).toHaveFocus()
      expect(screen.getAllByRole("dialog", { name: "Search commands" })).toHaveLength(1)
      expect(addListener.mock.calls.filter(([event]) => event === "tldw:open-command-palette")).toHaveLength(1)
      expect(removeListener.mock.calls.filter(([event]) => event === "tldw:open-command-palette")).toHaveLength(0)

      fireEvent.keyDown(input, { key: "Escape" })
      await waitFor(() => expect(screen.queryByRole("dialog", { name: "Search commands" })).not.toBeInTheDocument())
      await waitFor(() => expect(trigger).toHaveFocus())
    })

    it.each([true, false])("keeps the existing page-help availability when hideHeader=%s", async (hidden) => {
      const view = render(tree(false, false))
      view.rerender(tree(hidden))
      await waitFor(() => expect(Boolean(screen.queryByTestId("shell-header"))).toBe(!hidden))
      act(() => window.dispatchEvent(new CustomEvent("tldw:open-help-modal")))
      expect(await screen.findByRole("dialog", { name: "Page help" })).toBeInTheDocument()
      expect(screen.getAllByRole("dialog", { name: "Page help" })).toHaveLength(1)
    })
  })
}

// AX-01: the palette's Switch Model opens the composer's model picker when a
// chat composer is on the page, and the chat settings everywhere else.
for (const { name, Layout } of layouts) {
  describe(`${name} palette Switch Model`, () => {
    const chooseSwitchModel = async () => {
      render(
        <MemoryRouter initialEntries={["/chat"]}>
          <Layout>
            <button type="button">Focus before palette</button>
          </Layout>
        </MemoryRouter>
      )
      const trigger = screen.getByRole("button", { name: "Focus before palette" })
      trigger.focus()
      fireEvent.keyDown(trigger, { key: "k", ctrlKey: true })
      const input = await screen.findByRole("combobox", { name: "Search commands" })
      fireEvent.change(input, { target: { value: "Switch Model" } })
      fireEvent.click(screen.getByRole("option", { name: /^Switch Model/ }))
    }

    it("opens the composer's model picker when one is on the page", async () => {
      const picker = vi.fn((event: Event) => event.preventDefault())
      window.addEventListener("tldw:open-model-selector", picker)
      try {
        await chooseSwitchModel()
        expect(picker).toHaveBeenCalledTimes(1)
        await act(async () => {
          await new Promise((resolve) => window.setTimeout(resolve, 10))
        })
        expect(screen.queryByTestId("current-chat-model-settings")).toBeNull()
      } finally {
        window.removeEventListener("tldw:open-model-selector", picker)
      }
    })

    it("falls back to the chat settings when no model picker is on the page", async () => {
      await chooseSwitchModel()
      expect(await screen.findByTestId("current-chat-model-settings")).toBeInTheDocument()
    })
  })
}

it.each(layouts)("$name keeps one current prompt command after nested header changes", async ({ Layout }) => {
  const previousAction = vi.fn()
  const currentAction = vi.fn()
  promptState.commands = [{ id: "prompt-current", label: "Current prompt", icon: null, action: previousAction, category: "prompt" }]
  const tree = (hidden: boolean) => <MemoryRouter><Layout><Layout hideHeader={hidden}><div>Route</div></Layout></Layout></MemoryRouter>
  const view = render(tree(false))
  act(() => window.dispatchEvent(new CustomEvent("tldw:open-command-palette")))
  const input = await screen.findByRole("combobox", { name: "Search commands" })
  await waitFor(() => expect(input).toHaveFocus())
  fireEvent.change(input, { target: { value: "Current prompt" } })
  promptState.commands = [{ id: "prompt-current", label: "Current prompt", icon: null, action: currentAction, category: "prompt" }]
  view.rerender(tree(true))
  await waitFor(() => expect(screen.queryByTestId("shell-header")).not.toBeInTheDocument())
  expect(input).toHaveValue("Current prompt")
  const command = screen.getAllByRole("option", { name: "Current prompt" })
  expect(command).toHaveLength(1)
  fireEvent.click(command[0])
  expect(currentAction).toHaveBeenCalledTimes(1)
  expect(previousAction).not.toHaveBeenCalled()
})


it('lets the compact debug page own one real command palette inside its hidden Web shell', async () => {
  const toggleSidebar = vi.fn();
  render(
    <MemoryRouter initialEntries={['/__debug__/sidepanel-chat']}>
      <WebLayout hideHeader hideSidebar>
        <button type="button">Compact trigger</button>
        <CommandPaletteHost
          commandPaletteProps={{ scope: 'sidepanel', onToggleSidebar: toggleSidebar }}
        />
      </WebLayout>
    </MemoryRouter>
  );
  const trigger = screen.getByRole('button', { name: 'Compact trigger' });
  trigger.focus();
  fireEvent.keyDown(trigger, { key: 'k', ctrlKey: true });
  await waitFor(() =>
    expect(screen.getAllByRole('dialog', { name: 'Search commands' })).toHaveLength(1)
  );
  const input = screen.getByRole('combobox', { name: 'Search commands' });
  await waitFor(() => expect(input).toHaveFocus());
  fireEvent.change(input, { target: { value: 'Toggle Sidebar' } });
  fireEvent.click(screen.getByRole('option', { name: /^Toggle Sidebar/ }));
  expect(toggleSidebar).toHaveBeenCalledOnce();
  await waitFor(() =>
    expect(screen.queryByRole('dialog', { name: 'Search commands' })).not.toBeInTheDocument()
  );
});


it('keeps the Find destination focused after the real palette closes', async () => {
  const find = vi.fn(() => screen.getByRole('textbox', { name: 'Conversation search' }).focus());
  render(
    <MemoryRouter initialEntries={['/__debug__/sidepanel-chat']}>
      <WebLayout hideHeader hideSidebar>
        <button type="button">Compact trigger</button>
        <input aria-label="Conversation search" />
        <CommandPaletteHost commandPaletteProps={{ scope: 'sidepanel', onSearchHistory: find }} />
      </WebLayout>
    </MemoryRouter>
  );
  const trigger = screen.getByRole('button', { name: 'Compact trigger' });
  trigger.focus();
  fireEvent.keyDown(trigger, { key: 'k', ctrlKey: true });
  const input = await screen.findByRole('combobox', { name: 'Search commands' });
  await waitFor(() => expect(input).toHaveFocus());
  fireEvent.click(screen.getByRole('option', { name: /^Find conversations/ }));
  await waitFor(() =>
    expect(screen.queryByRole('dialog', { name: 'Search commands' })).not.toBeInTheDocument()
  );
  await act(async () => {
    await new Promise((resolve) => window.setTimeout(resolve, 10));
  });
  expect(find).toHaveBeenCalledOnce();
  expect(screen.getByRole('textbox', { name: 'Conversation search' })).toHaveFocus();
});


it('cancels the old close focus return when a real palette reopens before its timer', async () => {
  render(
    <MemoryRouter initialEntries={['/__debug__/sidepanel-chat']}>
      <WebLayout hideHeader hideSidebar>
        <button type="button">Compact trigger</button>
        <CommandPaletteHost commandPaletteProps={{ scope: 'sidepanel' }} />
      </WebLayout>
    </MemoryRouter>
  );
  const trigger = screen.getByRole('button', { name: 'Compact trigger' });
  trigger.focus();
  fireEvent.keyDown(trigger, { key: 'k', ctrlKey: true });
  const input = await screen.findByRole('combobox', { name: 'Search commands' });
  await waitFor(() => expect(input).toHaveFocus());
  const oldReturn = vi.spyOn(trigger, 'focus');
  vi.useFakeTimers();
  try {
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Search commands' })).not.toBeInTheDocument();
    expect(document.body).toHaveFocus();
    act(() => window.dispatchEvent(new CustomEvent('tldw:open-command-palette')));
    expect(screen.getByRole('dialog', { name: 'Search commands' })).toBeInTheDocument();
    act(() => vi.runOnlyPendingTimers());
    expect(oldReturn).not.toHaveBeenCalled();
    expect(screen.getByRole('combobox', { name: 'Search commands' })).toHaveFocus();
  } finally {
    vi.useRealTimers();
  }
});
