import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import type { JSDOM } from "jsdom"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  getProfilePreferences: vi.fn(),
  updateCurrentUserProfile: vi.fn(),
  resolveServicePromptScope: vi.fn(),
}))

const verifiedScope = {
  config: { serverUrl: "https://chat.example.test", authMode: "multi-user" as const },
  userId: 7,
}

// The composer reads its saved preferences for the account it verified.
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: (...args: unknown[]) =>
    mocks.resolveServicePromptScope(...args),
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getProfilePreferences: (...args: unknown[]) =>
      mocks.getProfilePreferences(...args),
    updateCurrentUserProfile: (...args: unknown[]) =>
      mocks.updateCurrentUserProfile(...args),
  },
}))

import {
  COMPOSER_ENABLED_PREFERENCE_KEY,
  COMPOSER_ENABLED_PROFILE_KEY,
  useComposerEnabledPreference,
} from "../hooks/useComposerEnabledPreference"
import { useComposerVariantPreference } from "../hooks/useComposerVariantPreference"
import { ComposerStyleSettings } from "../settings/ComposerStyleSettings"

const preference = (value: boolean) => ({
  preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: value },
})

describe("useComposerEnabledPreference", () => {
  beforeEach(() => {
    window.localStorage.clear()
    mocks.getProfilePreferences.mockReset()
    mocks.updateCurrentUserProfile.mockReset()
    mocks.resolveServicePromptScope.mockReset()
    mocks.resolveServicePromptScope.mockResolvedValue(verifiedScope)
    mocks.getProfilePreferences.mockResolvedValue({ preferences: {} })
    mocks.updateCurrentUserProfile.mockResolvedValue({})
  })

  it("defaults to false when no preference is stored", () => {
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    expect(result.current[0]).toBe(false)
  })

  it("reads '1' as true from localStorage", () => {
    window.localStorage.setItem(COMPOSER_ENABLED_PREFERENCE_KEY, "1")
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    expect(result.current[0]).toBe(true)
  })

  it("anything other than '1' reads as false", () => {
    window.localStorage.setItem(COMPOSER_ENABLED_PREFERENCE_KEY, "0")
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    expect(result.current[0]).toBe(false)
  })

  it("setEnabled(true) updates state + writes '1' to localStorage", () => {
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    act(() => {
      result.current[1](true)
    })
    expect(result.current[0]).toBe(true)
    expect(
      window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)
    ).toBe("1")
  })

  it("setEnabled(false) writes '0' to localStorage", () => {
    window.localStorage.setItem(COMPOSER_ENABLED_PREFERENCE_KEY, "1")
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    act(() => {
      result.current[1](false)
    })
    expect(result.current[0]).toBe(false)
    expect(
      window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)
    ).toBe("0")
  })

  it("hydrates true from server profile on mount", async () => {
    mocks.getProfilePreferences.mockResolvedValue({
      preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: true },
    })
    const { result } = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => {
      expect(result.current[0]).toBe(true)
    })
    expect(
      window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)
    ).toBe("1")
  })

  it("ignores non-boolean server values", async () => {
    mocks.getProfilePreferences.mockResolvedValue({
      preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: "yes" },
    })
    const { result } = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalled()
    })
    expect(result.current[0]).toBe(false)
  })

  it("survives a server fetch failure", async () => {
    mocks.getProfilePreferences.mockRejectedValue(new Error("network down"))
    window.localStorage.setItem(COMPOSER_ENABLED_PREFERENCE_KEY, "1")
    const { result } = renderHook(() => useComposerEnabledPreference())
    expect(result.current[0]).toBe(true)
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalled()
    })
    expect(result.current[0]).toBe(true)
  })

  it("setEnabled fires PATCH with the catalog key + boolean value", async () => {
    const { result } = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalled()
    })
    act(() => {
      result.current[1](true)
    })
    expect(mocks.updateCurrentUserProfile).toHaveBeenCalledWith({
      updates: [{ key: COMPOSER_ENABLED_PROFILE_KEY, value: true }],
    })
  })

  it("setEnabled does not throw when PATCH rejects", async () => {
    mocks.updateCurrentUserProfile.mockRejectedValue(
      new Error("server angry")
    )
    const { result } = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalled()
    })
    expect(() =>
      act(() => {
        result.current[1](true)
      })
    ).not.toThrow()
    expect(result.current[0]).toBe(true)
  })

  it("disableServerSync skips both GET and PATCH calls", () => {
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    act(() => {
      result.current[1](true)
    })
    expect(mocks.getProfilePreferences).not.toHaveBeenCalled()
    expect(mocks.updateCurrentUserProfile).not.toHaveBeenCalled()
  })

  it("does not let a late server hydrate overwrite a fresh local toggle", async () => {
    let resolveProfile:
      | ((value: { preferences: Record<string, unknown> }) => void)
      | undefined
    const pendingProfile = new Promise<{ preferences: Record<string, unknown> }>(
      (resolve) => {
        resolveProfile = resolve
      }
    )
    mocks.getProfilePreferences.mockReturnValue(pendingProfile)

    const { result } = renderHook(() => useComposerEnabledPreference())

    act(() => {
      result.current[1](true)
    })

    await act(async () => {
      resolveProfile?.({
        preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: false },
      })
      await pendingProfile
    })

    expect(result.current[0]).toBe(true)
    expect(
      window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)
    ).toBe("1")
  })

  it("does not hand a composer mounted after a write the read that started during it", async () => {
    let finishWrite: (value: unknown) => void = () => {}
    mocks.updateCurrentUserProfile.mockReturnValue(
      new Promise((resolve) => {
        finishWrite = resolve
      })
    )
    const writer = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
    })
    act(() => {
      writer.result.current[1](true)
    })

    // This hook does not read while its own write is pending, but the variant
    // preference shares the composer's read and can start one during the
    // PATCH, which then holds the old value.
    let resolveDuringWrite: (value: unknown) => void = () => {}
    mocks.getProfilePreferences.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveDuringWrite = resolve
      })
    )
    renderHook(() => useComposerVariantPreference())
    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
    })
    await act(async () => {
      finishWrite({})
    })

    mocks.getProfilePreferences.mockResolvedValueOnce({
      preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: true },
    })
    const later = renderHook(() => useComposerEnabledPreference())
    await act(async () => {
      resolveDuringWrite({
        preferences: { [COMPOSER_ENABLED_PROFILE_KEY]: false },
      })
    })

    await waitFor(() => {
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(3)
    })
    await waitFor(() => {
      expect(later.result.current[0]).toBe(true)
    })
  })

  it("picks up cross-tab storage events", () => {
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    expect(result.current[0]).toBe(false)

    act(() => {
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: COMPOSER_ENABLED_PREFERENCE_KEY,
          newValue: "1",
          oldValue: null,
          storageArea: window.localStorage,
        })
      )
    })
    expect(result.current[0]).toBe(true)
  })

  it("ignores storage events for unrelated keys", () => {
    const { result } = renderHook(() =>
      useComposerEnabledPreference({ disableServerSync: true })
    )
    act(() => {
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: "some-other-key",
          newValue: "1",
          oldValue: null,
          storageArea: window.localStorage,
        })
      )
    })
    expect(result.current[0]).toBe(false)
  })

  it("publishes one checkbox write to both mounted consumers and rejects their earlier profile read", async () => {
    let finish!: (value: ReturnType<typeof preference>) => void
    const earlier = new Promise<ReturnType<typeof preference>>((resolve) => { finish = resolve })
    mocks.getProfilePreferences.mockReturnValue(earlier)
    const main = renderHook(() => useComposerEnabledPreference())
    const sidepanel = renderHook(() => useComposerEnabledPreference())
    render(<ComposerStyleSettings />)
    const checkbox = screen.getByRole("checkbox", { name: /enable new composer/i })
    fireEvent.click(checkbox)
    expect(checkbox).toBeChecked()
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    await act(async () => { finish(preference(false)); await earlier })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    expect(localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)).toBe("1")
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
    expect(mocks.updateCurrentUserProfile.mock.calls).toEqual([[{
      updates: [{ key: COMPOSER_ENABLED_PROFILE_KEY, value: true }],
    }]])
  })

  it("revalidates both visible recipients on focus and visibility without echoing writes", async () => {
    let remote = false
    mocks.getProfilePreferences.mockImplementation(async () => preference(remote))
    const main = renderHook(() => useComposerEnabledPreference())
    const sidepanel = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => expect(localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)).toBe("0"))
    const reads = mocks.getProfilePreferences.mock.calls.length
    const setItem = vi.spyOn(Storage.prototype, "setItem")
    remote = true
    await act(async () => { window.dispatchEvent(new Event("focus")) })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(reads + 1)
    expect(setItem.mock.calls.filter(([key]) => key === COMPOSER_ENABLED_PREFERENCE_KEY)).toHaveLength(1)

    remote = false
    const visibility = vi.spyOn(document, "visibilityState", "get")
    visibility.mockReturnValue("hidden")
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(reads + 1)
    visibility.mockReturnValue("visible")
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([false, false])
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(reads + 2)
    expect(mocks.updateCurrentUserProfile).not.toHaveBeenCalled()
    main.unmount()
    sidepanel.unmount()
    await act(async () => {
      window.dispatchEvent(new Event("focus"))
      document.dispatchEvent(new Event("visibilitychange"))
    })
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(reads + 2)
  })

  it("does not revive an older profile value on focus while the local change is being saved", async () => {
    let finish!: () => void
    const saving = new Promise<void>((resolve) => { finish = resolve })
    mocks.updateCurrentUserProfile.mockReturnValue(saving)
    mocks.getProfilePreferences.mockResolvedValue(preference(false))
    const first = renderHook(() => useComposerEnabledPreference())
    const second = renderHook(() => useComposerEnabledPreference())
    await waitFor(() => expect(localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)).toBe("0"))
    act(() => { first.result.current[1](true) })
    await act(async () => { window.dispatchEvent(new Event("focus")) })
    expect([first.result.current[0], second.result.current[0]]).toEqual([true, true])
    expect(mocks.updateCurrentUserProfile).toHaveBeenCalledTimes(1)
    await act(async () => { finish(); await saving })
  })

  it("does not reuse a read that predates a native cross-tab preference change on focus", async () => {
    let finish!: (value: ReturnType<typeof preference>) => void
    const old = new Promise<ReturnType<typeof preference>>((resolve) => { finish = resolve })
    mocks.getProfilePreferences.mockReturnValueOnce(old).mockResolvedValue(preference(true))
    const main = renderHook(() => useComposerEnabledPreference())
    const sidepanel = renderHook(() => useComposerEnabledPreference())
    const receive = (area: Storage) => window.dispatchEvent(new StorageEvent("storage", {
      key: COMPOSER_ENABLED_PREFERENCE_KEY, newValue: "1", storageArea: area,
    }))
    const dom = (globalThis as unknown as { jsdom: JSDOM }).jsdom
    act(() => { receive(dom.window.sessionStorage) })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([false, false])
    act(() => { receive(localStorage) })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    await act(async () => {
      window.dispatchEvent(new Event("focus"))
      finish(preference(false))
      await old
    })
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
    expect(mocks.updateCurrentUserProfile).not.toHaveBeenCalled()
  })

  it("shares a fresh activation read when the original profile request has not settled", async () => {
    let finish!: (value: ReturnType<typeof preference>) => void
    const original = new Promise<ReturnType<typeof preference>>((resolve) => { finish = resolve })
    mocks.getProfilePreferences.mockReturnValueOnce(original).mockResolvedValue(preference(true))
    const main = renderHook(() => useComposerEnabledPreference())
    const sidepanel = renderHook(() => useComposerEnabledPreference())
    await act(async () => {
      window.dispatchEvent(new Event("focus"))
      document.dispatchEvent(new Event("visibilitychange"))
    })
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
    expect([main.result.current[0], sidepanel.result.current[0]]).toEqual([true, true])
    await act(async () => { finish(preference(false)); await original })
    expect(localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY)).toBe("1")
    expect(mocks.updateCurrentUserProfile).not.toHaveBeenCalled()
  })
})
