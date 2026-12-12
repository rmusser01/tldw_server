import type { ReactNode } from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { it, expect, vi } from "vitest"
import { useTtsPlaygroundPreferences } from "../useTtsPlaygroundPreferences"
import {
  LEGACY_TTS_SELECTION, loadTtsBackendPreferences, rememberTtsBackendSelection,
  saveTtsBackendPreferences, type TtsPreferenceSnapshot
} from "@/services/settings/tts-backend-preferences"

vi.mock("@/services/settings/tts-backend-preferences", async (original) => ({
  ...await original<typeof import("@/services/settings/tts-backend-preferences")>(),
  loadTtsBackendPreferences: vi.fn(),
  saveTtsBackendPreferences: vi.fn()
}))

it("does not create a broken write queue before the owner record is loaded", async () => {
  const scope = { key: [0, null, null] as const, ready: true, revision: 0 }
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  let hydrate!: (snapshot: TtsPreferenceSnapshot) => void
  const snapshot: TtsPreferenceSnapshot = { scope: scope.key, surface: "playground", record: null, expected: null, removalEpoch: 0 }
  vi.mocked(loadTtsBackendPreferences).mockImplementationOnce(() => new Promise((resolve) => { hydrate = resolve }))
    .mockResolvedValue({ ...snapshot, surface: "settings" })
  const edited = { ...LEGACY_TTS_SELECTION, voice: "Other" }
  vi.mocked(saveTtsBackendPreferences).mockResolvedValue({ ...snapshot, record: rememberTtsBackendSelection(null, edited) })
  const { result } = renderHook(() => useTtsPlaygroundPreferences(scope), { wrapper })
  await act(async () => { await expect(result.current.update(edited)).rejects.toThrow() })
  await act(async () => hydrate(snapshot))
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.update(edited) })
  expect(saveTtsBackendPreferences).toHaveBeenCalledWith(snapshot, expect.objectContaining({ active: edited }))
})

it("keeps a preset and its subsequent edits out of remembered history when switching backends", async () => {
  const scope = { key: [0, null, null] as const, ready: true, revision: 0 }
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const saved = { ...LEGACY_TTS_SELECTION, backend: "openrouter", model: "Vendor/Exact", voice: "Narrator" }
  const preset = { ...saved, voice: "Guide" }
  const snapshot: TtsPreferenceSnapshot = {
    scope: scope.key, surface: "playground", record: rememberTtsBackendSelection(null, saved), expected: null, removalEpoch: 0
  }
  vi.mocked(loadTtsBackendPreferences).mockReset().mockResolvedValue(snapshot)
  vi.mocked(saveTtsBackendPreferences).mockClear().mockResolvedValue(snapshot)
  const { result } = renderHook(() => useTtsPlaygroundPreferences(scope), { wrapper })
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.update(preset, { transient: true }) })
  await act(async () => { await result.current.update({ ...preset, format: "wav" }) })
  expect(result.current.selection).toMatchObject({ voice: "Guide", format: "wav" })
  expect(saveTtsBackendPreferences).not.toHaveBeenCalled()
  await act(async () => {
    await result.current.update(LEGACY_TTS_SELECTION, { switchBackend: true, outgoing: result.current.selection })
  })
  expect(saveTtsBackendPreferences).toHaveBeenCalledWith(snapshot, expect.objectContaining({
    active: LEGACY_TTS_SELECTION, entries: [LEGACY_TTS_SELECTION, saved]
  }))
})
