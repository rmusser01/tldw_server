import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ConfigProvider, Modal } from "antd"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { MemoryRouter, Route, Routes } from "react-router-dom"
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"

import commonEn from "@/assets/locale/en/common.json"
import settingsEn from "@/assets/locale/en/settings.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import { getLockAvailability, listAuthSessions, lockAccount } from "@/services/auth-sessions"
import { AccountLockControl } from "../AccountLockControl"

const mocks = vi.hoisted(() => ({
  accessToken: null as string | null,
  extension: false,
  logout: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({ bgRequest: vi.fn() }))
vi.mock("@/services/auth-sessions", async (orig) => ({
  ...(await orig<typeof import("@/services/auth-sessions")>()),
  getLockAvailability: vi.fn(),
  lockAccount: vi.fn(),
  listAuthSessions: vi.fn()
}))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { logout: (...a: unknown[]) => mocks.logout(...a) }
}))
vi.mock("@/utils/browser-runtime", () => ({ isExtensionRuntime: () => mocks.extension }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: { authMode: "multi-user", accessToken: mocks.accessToken },
    loading: false,
    authorityLoading: false
  })
}))

const availability = vi.mocked(getLockAvailability)
const lock = vi.mocked(lockAccount)
const sessionsList = vi.mocked(listAuthSessions)

const tokenFor = (claims: Record<string, unknown>) =>
  `h.${btoa(JSON.stringify(claims)).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_")}.s`

const renderControl = async () => {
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
      <MemoryRouter initialEntries={["/settings/sessions"]}>
        <Routes>
          <Route path="/settings/sessions" element={<AccountLockControl />} />
          <Route path="/login" element={<p>sign-in page</p>} />
          <Route path="/settings/tldw" element={<p>extension settings</p>} />
        </Routes>
      </MemoryRouter>
    </I18nextProvider>
  )
}

const offline = () => Object.assign(new Error("Failed to fetch (POST /x)"), { status: 0 })
const lockedError = () => ({ status: 423, details: { detail: { code: "account_locked" } } })

const available = () =>
  availability.mockResolvedValue({ available: true, reason: null, sent_to: ["a***@example.com"] })

/** Opens the confirmation and presses its OK button. */
const confirmLock = async () => {
  fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
  const dialog = await screen.findByRole("dialog")
  fireEvent.click(within(dialog).getByRole("button", { name: "Lock account" }))
}

// Without motion the confirmation leaves the DOM when it closes, so a test can see that it closed.
beforeAll(() => ConfigProvider.config({ theme: { token: { motion: false } } }))
// antd ignores a falsy theme here: an empty one is the reset.
afterAll(() => ConfigProvider.config({ theme: {} }))

afterEach(() => {
  Modal.destroyAll()
  vi.restoreAllMocks()
})

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
  mocks.accessToken = null
  mocks.extension = false
  mocks.logout.mockResolvedValue(undefined)
  available()
})

describe("AccountLockControl", () => {
  it("lists the masked addresses and what happens in the confirmation", async () => {
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveTextContent("Lock your account?")
    expect(dialog).toHaveTextContent("An unlock link goes to a***@example.com.")
    expect(dialog).toHaveTextContent("Every session of this account ends, including this one.")
    expect(dialog).toHaveTextContent(
      "While the account is locked, scheduled tasks are skipped and queued jobs wait. Running workflows are cancelled. A job that is already running finishes."
    )
    expect(dialog).not.toHaveTextContent("You are an administrator.")
  })

  it("joins two addresses with a comma", async () => {
    availability.mockResolvedValue({
      available: true,
      reason: null,
      sent_to: ["n***@example.com", "o***@example.org"]
    })
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "An unlock link goes to n***@example.com, o***@example.org."
    )
  })

  it("omits email instructions when the availability response has no destination", async () => {
    availability.mockResolvedValue({ available: true, reason: null, sent_to: [] })
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveTextContent("Every session of this account ends")
    expect(dialog).not.toHaveTextContent(/an unlock link goes|open that link/i)
  })

  it("adds the administrator line for an admin's token", async () => {
    mocks.accessToken = tokenFor({ role: "admin" })
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "You are an administrator. If the unlock email cannot reach you, only an administrator with rights over this account, or the server console (reset_admin_password), can unlock it."
    )
  })

  it("renders nothing while availability loads", async () => {
    availability.mockReturnValue(new Promise(() => {}))
    const view = await renderControl()
    expect(availability).toHaveBeenCalledTimes(1)
    expect(view.container).toBeEmptyDOMElement()
  })

  it("locks, signs this browser out, records the notice and opens the sign-in page", async () => {
    lock.mockResolvedValue({ locked: true, email_sent: true, sent_to: ["a***@example.com"] })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
    expect(lock).toHaveBeenCalledTimes(1)
    expect(mocks.logout).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem("tldw:account-locked")).toBe("locked")
  })

  it("opens the extension settings instead in the extension", async () => {
    mocks.extension = true
    lock.mockResolvedValue({ locked: true, email_sent: true, sent_to: [] })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("extension settings")).toBeInTheDocument()
  })

  it("still records the notice and leaves when logout throws", async () => {
    mocks.logout.mockRejectedValue(new Error("offline"))
    lock.mockResolvedValue({ locked: true, email_sent: true, sent_to: [] })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
    expect(localStorage.getItem("tldw:account-locked")).toBe("locked")
  })

  it("records mail-failed when the unlock mail was not sent", async () => {
    lock.mockResolvedValue({ locked: true, email_sent: false, sent_to: [] })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
    expect(localStorage.getItem("tldw:account-locked")).toBe("mail-failed")
  })

  it("treats a 423 from the lock request as already locked", async () => {
    lock.mockRejectedValue(lockedError())
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
    expect(mocks.logout).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem("tldw:account-locked")).toBe("locked")
    expect(sessionsList).not.toHaveBeenCalled()
  })

  it("confirms a lock whose answer was lost", async () => {
    lock.mockRejectedValue(offline())
    sessionsList.mockRejectedValue(lockedError())
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
    expect(sessionsList).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem("tldw:account-locked")).toBe("locked")
  })

  it("confirms a lock after a 5xx the same way", async () => {
    lock.mockRejectedValue({ status: 502 })
    sessionsList.mockRejectedValue(lockedError())
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("sign-in page")).toBeInTheDocument()
  })

  it("says only that the lock failed when the check finds no lock", async () => {
    lock.mockRejectedValue(offline())
    sessionsList.mockResolvedValue([])
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("Could not lock the account. Try again.")).toBeInTheDocument()
    expect(mocks.logout).not.toHaveBeenCalled()
    expect(localStorage.getItem("tldw:account-locked")).toBeNull()
    expect(screen.getByRole("button", { name: "Lock account" })).toBeInTheDocument()
  })

  it("says the same when the check itself fails for another reason", async () => {
    lock.mockRejectedValue(offline())
    sessionsList.mockRejectedValue(new Error("down"))
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("Could not lock the account. Try again.")).toBeInTheDocument()
    expect(mocks.logout).not.toHaveBeenCalled()
  })

  it("does not check for a lock after an ordinary refusal", async () => {
    lock.mockRejectedValue({ status: 400 })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("Could not lock the account. Try again.")).toBeInTheDocument()
    expect(sessionsList).not.toHaveBeenCalled()
  })

  it("sends one lock request when the confirmation's OK handler runs twice", async () => {
    const confirm = vi.spyOn(Modal, "confirm")
    lock.mockReturnValue(new Promise(() => {}))
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    await screen.findByRole("dialog")
    const { onOk } = confirm.mock.calls[0][0]
    void onOk?.()
    void onOk?.()
    expect(lock).toHaveBeenCalledTimes(1) // no wait: the second call must find the first one pending
  })

  it("leaves out the unlock-link line when no address is listed", async () => {
    availability.mockResolvedValue({ available: true, reason: null, sent_to: [] })
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveTextContent("Every session of this account ends, including this one.")
    expect(dialog).not.toHaveTextContent("An unlock link goes to")
  })

  it.each([401, 403])("asks to sign in again when the lock request answers %i", async (status) => {
    lock.mockRejectedValue({ status })
    await renderControl()
    await confirmLock()
    expect(
      await screen.findByText("Could not lock the account. Sign in again, then try once more.")
    ).toBeInTheDocument()
    expect(sessionsList).not.toHaveBeenCalled()
  })

  it.each([
    ["single_user_mode", "not available in single-user mode"],
    ["mail_not_configured", "cannot send email"],
    ["public_url_not_configured", "PUBLIC_WEB_BASE_URL"],
    ["email_not_verified", "needs a verified email address"],
    [null, "not available on this server"]
  ])("explains why lock is unavailable (%s)", async (reason, text) => {
    availability.mockResolvedValue({ available: false, reason, sent_to: [] })
    await renderControl()
    expect(await screen.findByText(new RegExp(text))).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
  })

  it("shows the server's reason when the lock answers 409 lock_unavailable", async () => {
    lock.mockRejectedValue({
      status: 409,
      details: { detail: { code: "lock_unavailable", reason: "mail_not_configured" } }
    })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText(/cannot send email/)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
  })

  it("asks for a browser sign-in on interactive_session_required", async () => {
    lock.mockRejectedValue({ status: 403, details: { detail: { code: "interactive_session_required" } } })
    await renderControl()
    await confirmLock()
    expect(await screen.findByText("Sign in from a browser to lock the account.")).toBeInTheDocument()
    expect(sessionsList).not.toHaveBeenCalled()
  })

  it("asks for a browser sign-in when availability is refused as interactive_session_required", async () => {
    availability.mockRejectedValue({ status: 403, details: { detail: { code: "interactive_session_required" } } })
    await renderControl()
    expect(await screen.findByText("Sign in from a browser to lock the account.")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
  })

  it("tells the user to reload when availability cannot be checked", async () => {
    availability.mockRejectedValue(new Error("down"))
    await renderControl()
    expect(
      await screen.findByText("Could not check whether the account can be locked. Reload the page to try again.")
    ).toBeInTheDocument()
  })

  it("Cancel locks nothing", async () => {
    await renderControl()
    fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(lock).not.toHaveBeenCalled()
    expect(screen.queryByText("sign-in page")).toBeNull()
  })
})
