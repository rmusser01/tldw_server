import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Modal } from "antd"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import commonEn from "@/assets/locale/en/common.json"
import settingsEn from "@/assets/locale/en/settings.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import {
  getLockAvailability,
  listApiKeys,
  listAuthSessions,
  revokeAuthSession,
  revokeOtherAuthSessions,
  type AuthSession
} from "@/services/auth-sessions"
import { ActiveSessionsSettings } from "../ActiveSessionsSettings"

const mocks = vi.hoisted(() => ({ authMode: "multi-user" }))
const authMock = vi.hoisted(() => ({
  logout: vi.fn(),
  getCurrentUser: vi.fn(),
  requestPasswordReset: vi.fn()
}))

vi.mock("@/services/auth-sessions", () => ({
  listAuthSessions: vi.fn(),
  revokeAuthSession: vi.fn(),
  revokeOtherAuthSessions: vi.fn(),
  getLockAvailability: vi.fn(),
  lockAccount: vi.fn(),
  listApiKeys: vi.fn(),
  unsuspendApiKey: vi.fn(),
  API_KEY_NOT_SUSPENDED_CODE: "api_key_not_suspended",
  lockUnavailableReason: () => undefined,
  isInteractiveRequiredError: (e: unknown) =>
    (e as { errorCode?: string })?.errorCode === "interactive_session_required"
}))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: authMock }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: { authMode: mocks.authMode },
    loading: false,
    authorityLoading: false
  })
}))

const session = (over: Partial<AuthSession>): AuthSession => ({
  id: 1,
  ip_address: "203.0.113.7",
  user_agent: null,
  device_label: "Chrome on macOS",
  created_at: "2026-11-25T14:03:00Z",
  last_activity: "2026-11-25T14:41:00Z",
  expires_at: "2026-12-25T14:03:00Z",
  is_current: false,
  same_install: false,
  ...over
})
const current = session({ id: 1, is_current: true })
const other = session({
  id: 2,
  device_label: "Safari on iOS",
  ip_address: "198.51.100.9",
  created_at: "2026-11-24T09:12:00Z",
  last_activity: "2026-11-24T18:30:00Z"
})

const renderPage = async (entry = "/settings/sessions") => {
  const i18n = createInstance()
  await i18n.use(ICUWithInterpolation).init({
    lng: "en",
    fallbackLng: false,
    ns: ["settings", "common"],
    defaultNS: "settings",
    resources: { en: { common: commonEn, settings: settingsEn } },
    interpolation: { escapeValue: false }
  })
  return render(
    <I18nextProvider i18n={i18n}>
      <MemoryRouter initialEntries={[entry]}>
        <ActiveSessionsSettings />
      </MemoryRouter>
    </I18nextProvider>
  )
}

const list = vi.mocked(listAuthSessions)

const landing = (kind: string) => JSON.stringify({ kind, at: Date.now() })

afterEach(() => {
  vi.restoreAllMocks()
})

beforeEach(() => {
  vi.clearAllMocks()
  sessionStorage.clear()
  vi.mocked(listApiKeys).mockResolvedValue([])
  mocks.authMode = "multi-user"
  list.mockResolvedValue([current, other])
  vi.mocked(revokeAuthSession).mockResolvedValue(undefined)
  vi.mocked(revokeOtherAuthSessions).mockResolvedValue({ sessions_revoked: 1 })
  vi.mocked(getLockAvailability).mockResolvedValue({ available: true, reason: null, sent_to: [] })
})

describe("ActiveSessionsSettings", () => {
  it("shows the unlocked notice once", async () => {
    sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
    const first = await renderPage()
    expect(await screen.findByText("Your account is unlocked")).toBeInTheDocument()
    first.unmount()
    await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.queryByText("Your account is unlocked")).toBeNull()
  })

  it("shows the take-back notice saying two-factor authentication was turned off", async () => {
    sessionStorage.setItem("tldw:unlock-landing", landing("taken_back"))
    await renderPage()
    expect(await screen.findByText(/the password set before the take-back no longer works/)).toBeInTheDocument()
    expect(
      screen.getByText(
        /If two-factor authentication was on, it was turned off, because the authenticator may not have been yours\./
      )
    ).toBeInTheDocument()
    expect(screen.queryByText(/an authenticator code you never set up/)).toBeNull()
    expect(
      screen.getByText(/What the take-back paused or removed is listed in your notifications\./)
    ).toBeInTheDocument()
  })

  it("reads a server time without a zone as UTC", async () => {
    const originalTimezone = process.env.TZ
    process.env.TZ = "America/Los_Angeles"
    try {
      list.mockResolvedValue([
        current,
        session({ id: 3, created_at: "2026-11-29T08:02:58", last_activity: "2026-11-29T08:02:58Z" })
      ])
      await renderPage()
      const zoneless = await screen.findByTitle("2026-11-29T08:02:58")
      expect(zoneless.textContent).toBe(screen.getByTitle("2026-11-29T08:02:58Z").textContent)
    } finally {
      if (originalTimezone === undefined) delete process.env.TZ
      else process.env.TZ = originalTimezone
    }
  })

  // guard: passes before the notice exists; a query string anyone can craft must never show it
  it("shows no notice from a crafted query string", async () => {
    await renderPage("/settings/sessions?unlocked=1&reset=1")
    await screen.findByText("Safari on iOS")
    expect(screen.queryByText(/Your account is unlocked/)).toBeNull()
  })

  // guard: passes before the notice exists; the landing read must not break the page when storage throws
  it("shows no notice and still renders when storage refuses", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked")
    })
    await renderPage()
    expect(await screen.findByRole("heading", { name: "Signed-in devices" })).toBeInTheDocument()
    await screen.findByText("Safari on iOS")
    expect(screen.queryByText(/Your account is unlocked/)).toBeNull()
  })

  it("titles the session list independently of the settings layout's h1", async () => {
    await renderPage()
    expect(await screen.findByRole("heading", { level: 2, name: "Signed-in devices" })).toBeInTheDocument()
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull()
  })

  // guard: passes before; the page itself asks once, and the criterion's other fetches are other components'
  it("asks for the sessions list once when the page loads", async () => {
    await renderPage()
    await screen.findByText("Safari on iOS")
    await act(() => new Promise((resolve) => setTimeout(resolve, 0))) // effects that follow the data
    expect(list).toHaveBeenCalledTimes(1)
  })

  // guard: both clicks land before a state update; only the ref stops the second
  it("sends one reset-link request when the button is clicked twice", async () => {
    authMock.getCurrentUser.mockReturnValue(new Promise(() => {}))
    sessionStorage.setItem("tldw:unlock-landing", landing("taken_back"))
    await renderPage()
    const button = await screen.findByRole("button", { name: "Email me a link to set a new password" })
    act(() => {
      button.click()
      button.click()
    })
    expect(authMock.getCurrentUser).toHaveBeenCalledTimes(1)
  })

  it("Email me a link to set a new password mails the signed-in address", async () => {
    const user = userEvent.setup()
    authMock.getCurrentUser.mockResolvedValue({ id: 1, username: "alice", email: "alice@example.com", is_active: true })
    authMock.requestPasswordReset.mockResolvedValue("If the email exists, a reset link has been sent")
    sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
    await renderPage()
    await user.click(await screen.findByRole("button", { name: "Email me a link to set a new password" }))
    expect(authMock.requestPasswordReset).toHaveBeenCalledWith("alice@example.com")
    await waitFor(() =>
      expect(screen.getByText("If the email exists, a reset link has been sent")).toBeInTheDocument()
    )
  })

  it("says so when the account has no email address", async () => {
    const user = userEvent.setup()
    authMock.getCurrentUser.mockResolvedValue({ id: 1, username: "alice", is_active: true })
    sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
    await renderPage()
    await user.click(await screen.findByRole("button", { name: "Email me a link to set a new password" }))
    await waitFor(() =>
      expect(screen.getByText("This account has no email address. Ask an administrator to set a password.")).toBeInTheDocument()
    )
    expect(authMock.requestPasswordReset).not.toHaveBeenCalled()
  })

  it("says so when the reset link cannot be sent", async () => {
    const user = userEvent.setup()
    authMock.getCurrentUser.mockResolvedValue({ id: 1, username: "alice", email: "alice@example.com", is_active: true })
    authMock.requestPasswordReset.mockRejectedValue(new Error("down"))
    sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
    await renderPage()
    await user.click(await screen.findByRole("button", { name: "Email me a link to set a new password" }))
    await waitFor(() =>
      expect(screen.getByText("Could not send the link. Try again.")).toBeInTheDocument()
    )
  })

  describe("the keys sentence of the notice", () => {
    const suspended = {
      id: 7,
      name: "deploy-key",
      key_prefix: "tldw_ab12",
      created_at: "2026-11-20T10:00:00Z",
      last_used_at: null,
      last_used_ip: null,
      suspended_at: "2026-11-25T10:00:00Z"
    }
    const keysSentence = /stay suspended until you restore them below/

    it("is in the unlocked notice while a suspended key is listed", async () => {
      vi.mocked(listApiKeys).mockResolvedValue([suspended])
      sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
      await renderPage()
      await screen.findByText("deploy-key")
      expect(await screen.findByText(keysSentence)).toBeInTheDocument()
    })

    it("is in the take-back notice while a suspended key is listed", async () => {
      vi.mocked(listApiKeys).mockResolvedValue([suspended])
      sessionStorage.setItem("tldw:unlock-landing", landing("taken_back"))
      await renderPage()
      await screen.findByText("deploy-key")
      expect(await screen.findByText(/the lock or the email change stay suspended until you restore them below/)).toBeInTheDocument()
    })

    it("is left out when no key is suspended, and the rest of the notice stays", async () => {
      sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
      await renderPage()
      await waitFor(() => expect(listApiKeys).toHaveBeenCalledTimes(1))
      await act(async () => {})
      expect(screen.getByText("Your account is unlocked")).toBeInTheDocument()
      expect(screen.getByText(/If you did not lock the account yourself, set a new password\./)).toBeInTheDocument()
      expect(screen.queryByText(keysSentence)).toBeNull()
    })

    it("is left out when the key list answers 403", async () => {
      vi.mocked(listApiKeys).mockRejectedValue({ status: 403 })
      sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
      await renderPage()
      await waitFor(() => expect(listApiKeys).toHaveBeenCalledTimes(1))
      await act(async () => {})
      expect(screen.getByText("Your account is unlocked")).toBeInTheDocument()
      expect(screen.queryByText(keysSentence)).toBeNull()
    })
  })

  it("loads the key list only for a browser session in multi-user mode", async () => {
    await renderPage()
    await screen.findByText("Safari on iOS")
    await waitFor(() => expect(listApiKeys).toHaveBeenCalledTimes(1))
  })

  it("does not load the key list on a read-only list or in single-user mode", async () => {
    list.mockResolvedValue([other])
    const readOnly = await renderPage()
    await screen.findByText("Safari on iOS")
    await act(async () => {})
    expect(listApiKeys).not.toHaveBeenCalled()
    readOnly.unmount()
    list.mockResolvedValue([current, other])
    mocks.authMode = "single-user"
    await renderPage()
    await screen.findByText("Safari on iOS")
    await act(async () => {})
    expect(listApiKeys).not.toHaveBeenCalled()
  })

  it("renders the loading state, then one row per session with This device on the current row only", async () => {
    await renderPage()
    expect(screen.getByText("Loading your sessions...")).toBeInTheDocument()
    expect(await screen.findByText("Safari on iOS")).toBeInTheDocument()
    expect(screen.getByText("Chrome on macOS")).toBeInTheDocument()
    expect(screen.getAllByText("This device")).toHaveLength(1)
    const row = screen.getByText("Chrome on macOS").closest("tr") as HTMLElement
    expect(within(row).getByText("This device")).toBeInTheDocument()
  })

  it("the actions column has an accessible header name", async () => {
    await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.getByRole("columnheader", { name: "Actions" })).toBeInTheDocument()
  })

  it("the current row has no Sign out button; other rows have one labelled with device and time", async () => {
    await renderPage()
    await screen.findByText("Safari on iOS")
    const buttons = screen.getAllByRole("button", { name: /^Sign out Safari on iOS, signed in / })
    expect(buttons).toHaveLength(1)
    expect(screen.queryByRole("button", { name: /^Sign out Chrome on macOS/ })).toBeNull()
  })

  it('Sign out calls revokeAuthSession with that id, reloads, announces "Signed out Safari on iOS." in the status region and moves focus to the heading', async () => {
    const user = userEvent.setup()
    await renderPage()
    await screen.findByText("Safari on iOS")
    list.mockResolvedValue([current])
    await user.click(screen.getByRole("button", { name: /^Sign out Safari on iOS/ }))
    expect(revokeAuthSession).toHaveBeenCalledWith(2)
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent(
        "Signed out Safari on iOS. 0 other sessions remain."
      )
    )
    expect(list).toHaveBeenCalledTimes(2)
    expect(screen.getByRole("heading", { level: 2, name: "Signed-in devices" })).toHaveFocus()
  })

  it("Sign out all other sessions asks for confirmation with the count; Cancel calls nothing", async () => {
    const user = userEvent.setup()
    await renderPage()
    await screen.findByText("Safari on iOS")
    await user.click(screen.getByRole("button", { name: "Sign out all other sessions" }))
    const dialog = await screen.findByRole("dialog", { name: "Sign out all other sessions?" })
    expect(screen.getByText(/1 other session will be signed out\. This device stays signed in\./)).toBeInTheDocument()
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }))
    expect(revokeOtherAuthSessions).not.toHaveBeenCalled()
  })

  it("confirming calls revokeOtherAuthSessions, reloads and announces the result", async () => {
    const user = userEvent.setup()
    const confirm = vi.spyOn(Modal, "confirm")
    await renderPage()
    await screen.findByText("Safari on iOS")
    await user.click(screen.getByRole("button", { name: "Sign out all other sessions" }))
    list.mockResolvedValue([current])
    await user.click(await screen.findByRole("button", { name: "Sign out other sessions" }))
    await waitFor(() => expect(revokeOtherAuthSessions).toHaveBeenCalledTimes(1))
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Signed out 1 other session.")
    )
    // jsdom never finishes antd's close animation, so afterClose is invoked by hand: this pins
    // that the heading takes focus only once the modal has closed (after its focus restore).
    const heading = screen.getByRole("heading", { level: 2, name: "Signed-in devices" })
    expect(heading).not.toHaveFocus()
    confirm.mock.calls[0][0].afterClose?.()
    expect(heading).toHaveFocus()
  })

  it("Sign out all other sessions is disabled when only this device is listed", async () => {
    list.mockResolvedValue([current])
    await renderPage()
    await screen.findByText("Chrome on macOS")
    expect(screen.getByRole("button", { name: "Sign out all other sessions" })).toBeDisabled()
  })

  it("shows the read-only notice and disables sign-out when no row is current", async () => {
    list.mockResolvedValue([other])
    await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.getByText("Sessions are read-only on this connection")).toBeInTheDocument()
    expect(screen.getByText(/This connection uses an API key\. Sign in with the browser to sign sessions out\./)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /^Sign out Safari on iOS/ })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Sign out all other sessions" })).toBeDisabled()
  })

  it("a failed reload after a successful sign-out shows the load error and no remaining-count claim", async () => {
    const user = userEvent.setup()
    await renderPage()
    await screen.findByText("Safari on iOS")
    list.mockRejectedValue(new Error("down"))
    await user.click(screen.getByRole("button", { name: /^Sign out Safari on iOS/ }))
    expect(await screen.findByText("Could not load your sessions")).toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent(/^Signed out Safari on iOS\.$/)
  })

  it("shows the browser-sign-in warning when the server answers interactive_session_required", async () => {
    const user = userEvent.setup()
    vi.mocked(revokeAuthSession).mockRejectedValue({ errorCode: "interactive_session_required" })
    await renderPage()
    await screen.findByText("Safari on iOS")
    await user.click(screen.getByRole("button", { name: /^Sign out Safari on iOS/ }))
    expect(await screen.findByText("Sign in from a browser to sign sessions out.")).toBeInTheDocument()
  })

  it("shows a generic error when sign-out fails otherwise", async () => {
    const user = userEvent.setup()
    vi.mocked(revokeAuthSession).mockRejectedValue(new Error("boom"))
    await renderPage()
    await screen.findByText("Safari on iOS")
    await user.click(screen.getByRole("button", { name: /^Sign out Safari on iOS/ }))
    expect(await screen.findByText("Could not sign out that session. Try again.")).toBeInTheDocument()
  })

  it("shows the error alert with Try again, and Try again reloads", async () => {
    const user = userEvent.setup()
    list.mockRejectedValueOnce(new Error("down"))
    await renderPage()
    expect(await screen.findByText("Could not load your sessions")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByText("Safari on iOS")).toBeInTheDocument()
    expect(list).toHaveBeenCalledTimes(2)
  })

  it("shows the empty state for an empty list", async () => {
    list.mockResolvedValue([])
    await renderPage()
    expect(await screen.findByText("No sessions to show")).toBeInTheDocument()
    expect(screen.getByText("Sessions appear here for browsers signed in to this account.")).toBeInTheDocument()
  })

  it("loads lock availability only for a browser session in multi-user mode", async () => {
    const availability = vi.mocked(getLockAvailability)
    const view = await renderPage()
    await screen.findByText("Safari on iOS")
    expect(await screen.findByRole("button", { name: "Lock account" })).toBeInTheDocument()
    expect(availability).toHaveBeenCalledTimes(1)
    view.unmount()

    // an API-key connection lists sessions but none is current
    availability.mockClear()
    list.mockResolvedValue([other])
    const readOnlyView = await renderPage()
    await screen.findByText("Sessions are read-only on this connection")
    expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
    expect(availability).not.toHaveBeenCalled()
    readOnlyView.unmount()

    availability.mockClear()
    list.mockResolvedValue([current, other])
    mocks.authMode = "single-user"
    await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
    expect(availability).not.toHaveBeenCalled()
  })

  it('shows "If you did not sign in, rotate your API key." in single-user mode and not in multi-user mode', async () => {
    mocks.authMode = "single-user"
    const view = await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.getByText("If you did not sign in, rotate your API key.")).toBeInTheDocument()
    view.unmount()
    mocks.authMode = "multi-user"
    await renderPage()
    await screen.findByText("Safari on iOS")
    expect(screen.queryByText("If you did not sign in, rotate your API key.")).toBeNull()
  })
})
