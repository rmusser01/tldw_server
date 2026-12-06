import { act, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeEach, describe, expect, it, vi } from "vitest"

import commonEn from "@/assets/locale/en/common.json"
import settingsEn from "@/assets/locale/en/settings.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import { listApiKeys, unsuspendApiKey, type UserApiKey } from "@/services/auth-sessions"
import { SuspendedApiKeys } from "../SuspendedApiKeys"

vi.mock("@/services/auth-sessions", () => ({
  listApiKeys: vi.fn(),
  unsuspendApiKey: vi.fn(),
  API_KEY_NOT_SUSPENDED_CODE: "api_key_not_suspended",
  isInteractiveRequiredError: (e: unknown) =>
    (e as { errorCode?: string })?.errorCode === "interactive_session_required"
}))

const list = vi.mocked(listApiKeys)
const restore = vi.mocked(unsuspendApiKey)

const key = (over: Partial<UserApiKey>): UserApiKey => ({
  id: 7,
  name: "deploy-key",
  key_prefix: "tldw_ab12",
  created_at: "2026-11-20T10:00:00Z",
  last_used_at: null,
  last_used_ip: null,
  suspended_at: "2026-11-25T10:00:00Z",
  ...over
})
const active = key({ id: 8, name: "active-key", key_prefix: "tldw_zz99", suspended_at: null })

const renderKeys = async (onCount?: (n: number) => void) => {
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
      <SuspendedApiKeys formatTime={(iso) => `at ${iso}`} onCount={onCount} />
    </I18nextProvider>
  )
}

const settle = async () => {
  await waitFor(() => expect(list).toHaveBeenCalledTimes(1))
  await act(async () => {})
}

beforeEach(() => {
  vi.clearAllMocks()
  list.mockResolvedValue([key({}), active])
})

describe("SuspendedApiKeys", () => {
  it("lists only suspended keys with name, prefix, created, last used and IP", async () => {
    list.mockResolvedValue([
      key({ last_used_at: "2026-11-26T08:00:00Z", last_used_ip: "203.0.113.5" }),
      active
    ])
    await renderKeys()
    expect(await screen.findByRole("heading", { name: "Suspended API keys" })).toBeInTheDocument()
    expect(screen.getByText("deploy-key")).toBeInTheDocument()
    expect(screen.getByText("tldw_ab12")).toBeInTheDocument()
    expect(screen.getByText("at 2026-11-20T10:00:00Z")).toBeInTheDocument()
    expect(screen.getByText("at 2026-11-26T08:00:00Z")).toBeInTheDocument()
    expect(screen.getByText("203.0.113.5")).toBeInTheDocument()
    expect(screen.queryByText("active-key")).toBeNull()
  })

  it("shows Never and a dash for a key that was never used", async () => {
    await renderKeys()
    await screen.findByText("deploy-key")
    expect(screen.getByText("Never")).toBeInTheDocument()
    expect(screen.getByText("-")).toBeInTheDocument()
  })

  it("renders nothing when no key is suspended", async () => {
    list.mockResolvedValue([active])
    const { container } = await renderKeys()
    await settle()
    expect(container).toBeEmptyDOMElement()
  })

  it("renders nothing when the list answers 403", async () => {
    list.mockRejectedValue({ status: 403, details: { detail: "Email verification required" } })
    const { container } = await renderKeys()
    await settle()
    expect(container).toBeEmptyDOMElement()
  })

  it("renders nothing when the list cannot be loaded", async () => {
    list.mockRejectedValue({ status: 0 })
    const { container } = await renderKeys()
    await settle()
    expect(container).toBeEmptyDOMElement()
  })

  it("restores a key, removes its row and announces it", async () => {
    const user = userEvent.setup()
    restore.mockResolvedValue(key({ suspended_at: null }))
    await renderKeys()
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    expect(restore).toHaveBeenCalledWith(7)
    await waitFor(() => expect(screen.queryByText("tldw_ab12")).toBeNull())
    expect(screen.getByRole("status")).toHaveTextContent("Restored deploy-key. It works again.")
    expect(list).toHaveBeenCalledTimes(1)
  })

  it("reports the number of suspended rows after load and one fewer after a restore", async () => {
    const user = userEvent.setup()
    const onCount = vi.fn()
    restore.mockResolvedValue(key({ suspended_at: null }))
    await renderKeys(onCount)
    await screen.findByText("deploy-key")
    expect(onCount).toHaveBeenLastCalledWith(1)
    await user.click(screen.getByRole("button", { name: "Restore deploy-key" }))
    await waitFor(() => expect(onCount).toHaveBeenLastCalledWith(0))
  })

  it("asks for a browser sign-in on interactive_session_required", async () => {
    const user = userEvent.setup()
    restore.mockRejectedValue({ status: 403, errorCode: "interactive_session_required" })
    await renderKeys()
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Sign in from a browser to restore API keys.")
    )
    expect(screen.getByText("tldw_ab12")).toBeInTheDocument()
  })

  it("says so on any other failure and keeps the row", async () => {
    const user = userEvent.setup()
    restore.mockRejectedValue({ status: 503 })
    await renderKeys()
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Could not restore the key. Try again.")
    )
    expect(screen.getByText("tldw_ab12")).toBeInTheDocument()
  })

  it("reloads and explains when the key was already restored", async () => {
    const user = userEvent.setup()
    restore.mockRejectedValue({ status: 404, errorCode: "api_key_not_suspended" })
    await renderKeys()
    list.mockResolvedValue([key({ id: 9, name: "other-key", key_prefix: "tldw_cd34" })])
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    expect(await screen.findByText("other-key")).toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent(
      "That key was already restored or no longer exists. The list below is reloaded; restore any key still in it that you created."
    )
    expect(list).toHaveBeenCalledTimes(2)
  })

  it("hides the section heading once the last key is restored", async () => {
    const user = userEvent.setup()
    restore.mockResolvedValue(key({ suspended_at: null }))
    await renderKeys()
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Restored deploy-key. It works again.")
    )
    expect(screen.queryByRole("heading", { name: "Suspended API keys" })).toBeNull()
    expect(screen.queryByText(/An account lock suspended these keys/)).toBeNull()
  })

  it("names keys that share a name apart by their prefix", async () => {
    list.mockResolvedValue([
      key({ id: 1, name: "ci", key_prefix: "tldw_ab" }),
      key({ id: 2, name: "ci", key_prefix: "tldw_cd" }),
      key({ id: 3, name: "solo", key_prefix: "tldw_ef" })
    ])
    await renderKeys()
    expect(await screen.findByRole("button", { name: "Restore ci, key tldw_ab" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Restore ci, key tldw_cd" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Restore solo" })).toBeInTheDocument()
  })

  // guard: both clicks land before the first one's state update disables the button, so only the ref stops the second
  it("sends one restore when Restore is clicked twice", async () => {
    restore.mockReturnValue(new Promise(() => {}))
    await renderKeys()
    const button = await screen.findByRole("button", { name: "Restore deploy-key" })
    act(() => {
      button.click()
      button.click()
    })
    expect(restore).toHaveBeenCalledTimes(1)
  })

  it("allows one restore at a time", async () => {
    const user = userEvent.setup()
    list.mockResolvedValue([key({}), key({ id: 9, name: "second", key_prefix: "tldw_cd34" })])
    let finish: (k: UserApiKey) => void = () => undefined
    restore.mockReturnValue(new Promise<UserApiKey>((resolve) => (finish = resolve)))
    await renderKeys()
    await user.click(await screen.findByRole("button", { name: "Restore deploy-key" }))
    await waitFor(() => expect(screen.getByRole("button", { name: "Restore second" })).toBeDisabled())
    expect(screen.getByRole("button", { name: "Restore deploy-key" })).toBeDisabled()
    await user.click(screen.getByRole("button", { name: "Restore second" }))
    expect(restore).toHaveBeenCalledTimes(1)
    await act(async () => finish(key({ suspended_at: null })))
    await waitFor(() => expect(screen.getByRole("button", { name: "Restore second" })).toBeEnabled())
  })
})
