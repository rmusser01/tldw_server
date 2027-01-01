import { act, renderHook, waitFor } from "@testing-library/react"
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
  COMPOSER_ENABLED_PROFILE_KEY,
  useComposerEnabledPreference,
} from "../hooks/useComposerEnabledPreference"
import {
  COMPOSER_VARIANT_PROFILE_KEY,
  useComposerVariantPreference,
} from "../hooks/useComposerVariantPreference"

type Profile = { preferences: Record<string, unknown> }

const deferredProfile = () => {
  let resolve: (value: Profile) => void = () => {}
  const promise = new Promise<Profile>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

// The chat composer mounts both preference hooks together.
const useComposerPreferences = () => ({
  enabled: useComposerEnabledPreference()[0],
  variant: useComposerVariantPreference()[0],
})

describe("composer profile preference reads (XP-16)", () => {
  beforeEach(() => {
    window.localStorage.clear()
    mocks.getProfilePreferences.mockReset()
    mocks.updateCurrentUserProfile.mockReset()
    mocks.resolveServicePromptScope.mockReset()
    mocks.resolveServicePromptScope.mockResolvedValue(verifiedScope)
    mocks.updateCurrentUserProfile.mockResolvedValue({})
  })

  it("reads the profile once when the composer mounts both preference hooks", async () => {
    const read = deferredProfile()
    mocks.getProfilePreferences.mockReturnValue(read.promise)

    const { result } = renderHook(() => useComposerPreferences())

    await act(async () => {
      read.resolve({
        preferences: {
          [COMPOSER_ENABLED_PROFILE_KEY]: true,
          [COMPOSER_VARIANT_PROFILE_KEY]: "v5",
        },
      })
      await read.promise
    })

    expect(result.current).toEqual({ enabled: true, variant: "v5" })
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
  })

  it("reads the profile for the account it verified, once for both hooks", async () => {
    mocks.getProfilePreferences.mockResolvedValue({ preferences: {} })

    renderHook(() => useComposerPreferences())

    await waitFor(() =>
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
    )
    expect(mocks.resolveServicePromptScope).toHaveBeenCalledTimes(1)
    expect(mocks.getProfilePreferences).toHaveBeenCalledWith({
      requestScope: verifiedScope,
      fresh: false,
    })
  })

  it("asks the shared read for a fresh answer when the composer becomes active again", async () => {
    mocks.getProfilePreferences.mockResolvedValue({ preferences: {} })
    renderHook(() => useComposerPreferences())
    await waitFor(() =>
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
    )
    await act(async () => {})

    // TASK-15856: returning to a surface may follow a change made in another
    // storage origin, so the activation read must not join an older one.
    await act(async () => {
      window.dispatchEvent(new Event("focus"))
    })

    await waitFor(() =>
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
    )
    expect(mocks.getProfilePreferences.mock.calls).toEqual([
      [{ requestScope: verifiedScope, fresh: false }],
      [{ requestScope: verifiedScope, fresh: true }],
    ])
  })

  it("does not read the profile when the account cannot be verified", async () => {
    window.localStorage.setItem("tldw:composerVariant", "v3")
    mocks.resolveServicePromptScope.mockRejectedValue(new Error("Signed out"))

    const { result } = renderHook(() => useComposerPreferences())

    await waitFor(() =>
      expect(mocks.resolveServicePromptScope).toHaveBeenCalledTimes(1)
    )
    await act(async () => {})
    expect(mocks.getProfilePreferences).not.toHaveBeenCalled()
    expect(result.current.variant).toBe("v3")
  })

  it("reads the profile again for a composer that mounts after the first read finished", async () => {
    mocks.getProfilePreferences.mockResolvedValue({ preferences: {} })
    const first = renderHook(() => useComposerPreferences())
    await waitFor(() =>
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(1)
    )
    await act(async () => {})
    first.unmount()

    mocks.getProfilePreferences.mockResolvedValue({
      preferences: { [COMPOSER_VARIANT_PROFILE_KEY]: "v3" },
    })
    const second = renderHook(() => useComposerPreferences())

    await waitFor(() => expect(second.result.current.variant).toBe("v3"))
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
  })

  it("does not hand a read from before an account change to a composer for the new account", async () => {
    const oldAccount = deferredProfile()
    mocks.getProfilePreferences.mockReturnValueOnce(oldAccount.promise)
    renderHook(() => useComposerVariantPreference())

    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:config-updated", {
          detail: { authorityChanged: true },
        })
      )
    })

    mocks.getProfilePreferences.mockResolvedValueOnce({
      preferences: { [COMPOSER_VARIANT_PROFILE_KEY]: "v3" },
    })
    const newAccount = renderHook(() => useComposerVariantPreference())

    await waitFor(() => expect(newAccount.result.current[0]).toBe("v3"))
    expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)

    await act(async () => {
      oldAccount.resolve({
        preferences: { [COMPOSER_VARIANT_PROFILE_KEY]: "v5" },
      })
      await oldAccount.promise
    })
    expect(newAccount.result.current[0]).toBe("v3")
  })

  it("does not hand a read from before a preference change to a composer that mounts after it", async () => {
    const beforeChange = deferredProfile()
    mocks.getProfilePreferences.mockReturnValueOnce(beforeChange.promise)
    const first = renderHook(() => useComposerVariantPreference())

    act(() => {
      first.result.current[1]("v5")
    })

    mocks.getProfilePreferences.mockResolvedValueOnce({
      preferences: { [COMPOSER_VARIANT_PROFILE_KEY]: "v5" },
    })
    const later = renderHook(() => useComposerVariantPreference())

    await waitFor(() =>
      expect(mocks.getProfilePreferences).toHaveBeenCalledTimes(2)
    )
    await act(async () => {
      beforeChange.resolve({
        preferences: { [COMPOSER_VARIANT_PROFILE_KEY]: "v1" },
      })
      await beforeChange.promise
    })
    expect(later.result.current[0]).toBe("v5")
  })
})
