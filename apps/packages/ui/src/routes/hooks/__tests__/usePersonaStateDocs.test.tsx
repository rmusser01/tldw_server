import { act, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { usePersonaStateDocs } from "../usePersonaStateDocs"

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { fetchWithAuth: request } }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))

const docs = (soul: string, identity = "", heartbeat = "") => ({
  soul_md: soul,
  identity_md: identity,
  heartbeat_md: heartbeat,
  last_modified: soul
})
const history = (id: string) => ({ entries: [{ entry_id: id, content: id, field: "soul_md" }] })
const response = (value: unknown) => ({ ok: true, json: async () => value })
const deferred = () => {
  let resolve!: (value: ReturnType<typeof response>) => void
  let reject!: (error: Error) => void
  const promise = new Promise<ReturnType<typeof response>>((yes, no) => {
    resolve = yes
    reject = no
  })
  return { promise, resolve, reject }
}

const editor = () => {
  const setError = vi.fn()
  const appendLog = vi.fn()
  const hook = renderHook(
    ({ persona }) =>
      usePersonaStateDocs({
        getTargetPersonaId: (override) => override || persona,
        setError,
        appendLog
      }),
    { initialProps: { persona: "A" } }
  )
  return { ...hook, setError, appendLog }
}

afterEach(() => {
  request.mockReset()
  vi.restoreAllMocks()
})

describe("Persona state request ownership", () => {
  it.each([
    ["soulMd", "setSoulMd", "savedSoulMd", "soul_md"],
    ["identityMd", "setIdentityMd", "savedIdentityMd", "identity_md"],
    ["heartbeatMd", "setHeartbeatMd", "savedHeartbeatMd", "heartbeat_md"]
  ] as const)(
    "keeps later %s edits dirty and sends them on the next save",
    async (field, edit, saved, wire) => {
      const { result } = editor()
      const first = deferred()
      request.mockReturnValueOnce(first.promise)
      act(() => result.current[edit]("submitted"))
      let inFlight!: ReturnType<typeof result.current.savePersonaStateDocs>
      act(() => {
        inFlight = result.current.savePersonaStateDocs()
      })
      act(() => result.current[edit]("typed later"))
      const payload = {
        ...docs("canonical soul", "canonical identity", "canonical heartbeat"),
        [wire]: "accepted"
      }
      await act(async () => {
        first.resolve(response(payload))
        await inFlight
      })
      expect(result.current[field]).toBe("typed later")
      expect(result.current[saved]).toBe("accepted")
      expect(result.current.stateLastModified).toBe("canonical soul")
      expect(result.current.hasUnsavedPersonaStateChanges).toBe(true)
      const other = field === "soulMd" ? "identityMd" : "soulMd"
      expect(result.current[other]).toBe(
        other === "identityMd" ? "canonical identity" : "canonical soul"
      )
      request.mockResolvedValueOnce(response({ ...payload, [wire]: "typed later" }))
      await act(async () => {
        await result.current.savePersonaStateDocs()
      })
      expect(request.mock.calls[1][1].body[wire]).toBe("typed later")
      expect(result.current.hasUnsavedPersonaStateChanges).toBe(false)
    }
  )

  it("clears the previous persona and ignores its documents and history after the new persona loads", async () => {
    const { result, rerender, setError } = editor()
    request
      .mockResolvedValueOnce(response(docs("initial A")))
      .mockResolvedValueOnce(response(history("initial A history")))
    await act(async () => {
      await result.current.loadPersonaStateDocs()
      await result.current.loadPersonaStateHistory()
    })
    const a = deferred(),
      aHistory = deferred()
    request.mockReturnValueOnce(a.promise).mockReturnValueOnce(aHistory.promise)
    let reads!: Promise<boolean[]>
    act(() => {
      reads = Promise.all([
        result.current.loadPersonaStateDocs(),
        result.current.loadPersonaStateHistory()
      ])
    })
    rerender({ persona: "B" })
    expect(result.current.soulMd).toBe("")
    expect(result.current.personaStateHistory).toEqual([])
    expect(result.current.personaStateHistoryLoaded).toBe(false)
    expect(result.current.personaStateLoading).toBe(false)
    request
      .mockResolvedValueOnce(response(docs("B docs")))
      .mockResolvedValueOnce(response(history("B history")))
    await act(async () => {
      await result.current.loadPersonaStateDocs()
      await result.current.loadPersonaStateHistory()
    })
    setError.mockClear()
    await act(async () => {
      a.resolve(response(docs("late A")))
      aHistory.resolve(response(history("late A history")))
      await reads
    })
    expect(result.current.soulMd).toBe("B docs")
    expect(result.current.savedSoulMd).toBe("B docs")
    expect(result.current.personaStateHistory).toEqual(history("B history").entries)
    expect(setError).not.toHaveBeenCalled()
  })

  it("ignores the old A request after navigating A to B to A, while the current read is busy", async () => {
    const { result, rerender, setError } = editor()
    const old = deferred(),
      current = deferred()
    request.mockReturnValueOnce(old.promise).mockReturnValueOnce(current.promise)
    let first!: Promise<boolean>, second!: Promise<boolean>
    act(() => {
      first = result.current.loadPersonaStateDocs()
    })
    rerender({ persona: "B" })
    rerender({ persona: "A" })
    act(() => {
      second = result.current.loadPersonaStateDocs()
    })
    setError.mockClear()
    await act(async () => {
      old.reject(new Error("obsolete A error"))
      await first
    })
    expect(result.current.personaStateLoading).toBe(true)
    expect(setError).not.toHaveBeenCalled()
    await act(async () => {
      current.resolve(response(docs("new A")))
      await second
    })
    expect(result.current.soulMd).toBe("new A")
    expect(result.current.personaStateLoading).toBe(false)
  })

  it("keeps the latest history when two requests for one persona resolve in reverse order", async () => {
    const { result } = editor()
    const older = deferred()
    request.mockReturnValueOnce(older.promise).mockResolvedValueOnce(response(history("newest")))
    let first!: Promise<boolean>
    act(() => {
      first = result.current.loadPersonaStateHistory()
    })
    await act(async () => {
      await result.current.loadPersonaStateHistory()
    })
    await act(async () => {
      older.resolve(response(history("older")))
      await first
    })
    expect(result.current.personaStateHistory).toEqual(history("newest").entries)
    expect(result.current.personaStateHistoryLoading).toBe(false)
  })

  it.each(["save", "restore", "archive"] as const)(
    "retires a pending %s and its notifications when the selected persona changes",
    async (action) => {
      const { result, rerender, setError, appendLog } = editor()
      vi.spyOn(window, "confirm").mockReturnValue(true)
      request.mockResolvedValueOnce(response(history("A entry")))
      await act(async () => {
        await result.current.loadPersonaStateHistory()
      })
      if (action === "save") act(() => result.current.setSoulMd("draft A"))
      const pending = deferred()
      request.mockReturnValueOnce(pending.promise)
      let write!: Promise<boolean | undefined>
      act(() => {
        write =
          action === "save"
            ? result.current.savePersonaStateDocs()
            : action === "restore"
              ? result.current.restorePersonaStateHistoryEntry("A entry")
              : result.current.archivePersonaStateHistoryEntry("A entry")
      })
      rerender({ persona: "B" })
      expect(result.current.personaStateSaving).toBe(false)
      expect(result.current.restoringStateEntryId).toBeNull()
      expect(result.current.archivingStateEntryId).toBeNull()
      act(() => result.current.setIdentityMd("new B draft"))
      setError.mockClear()
      appendLog.mockClear()
      await act(async () => {
        pending.resolve(response(docs("A on server")))
        await write
      })
      expect(result.current.soulMd).toBe("")
      expect(result.current.identityMd).toBe("new B draft")
      expect(result.current.savedSoulMd).toBe("")
      expect(result.current.hasUnsavedPersonaStateChanges).toBe(true)
      expect(request).toHaveBeenCalledTimes(2)
      expect(appendLog).not.toHaveBeenCalled()
      expect(setError).not.toHaveBeenCalled()
    }
  )

  it("honors cancelled discards and preserves typing after an accepted restore starts", async () => {
    const { result } = editor()
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    act(() => result.current.setSoulMd("possibly discard"))
    await act(async () => {
      await result.current.loadPersonaStateDocs()
      await result.current.restorePersonaStateHistoryEntry("entry")
      await result.current.archivePersonaStateHistoryEntry("entry")
    })
    expect(request).not.toHaveBeenCalled()
    expect(result.current.soulMd).toBe("possibly discard")
    confirm.mockReturnValue(true)
    const restore = deferred()
    request.mockReturnValueOnce(restore.promise).mockResolvedValueOnce(response(history("entry")))
    let pending!: Promise<boolean>
    act(() => {
      pending = result.current.restorePersonaStateHistoryEntry("entry")
    })
    act(() => result.current.setHeartbeatMd("typed during restore"))
    await act(async () => {
      restore.resolve(response(docs("restored", "id", "old rhythm")))
      await pending
    })
    expect(result.current.soulMd).toBe("restored")
    expect(result.current.heartbeatMd).toBe("typed during restore")
    expect(result.current.savedHeartbeatMd).toBe("old rhythm")
    expect(result.current.hasUnsavedPersonaStateChanges).toBe(true)
    expect(result.current.personaStateHistory).toEqual(history("entry").entries)
  })
  it("aborts the previous persona's requests and ignores a delayed write failure after unmount", async () => {
    const { result, rerender, unmount, appendLog, setError } = editor()
    const read = deferred(),
      write = deferred()
    request.mockReturnValueOnce(read.promise).mockReturnValueOnce(write.promise)
    let loading!: Promise<boolean>, saving!: Promise<boolean | undefined>
    act(() => {
      loading = result.current.loadPersonaStateHistory()
    })
    const aSignal = request.mock.calls[0][1].signal
    rerender({ persona: "B" })
    expect(aSignal.aborted).toBe(true)
    act(() => result.current.setSoulMd("B draft"))
    act(() => {
      saving = result.current.savePersonaStateDocs()
    })
    const bSignal = request.mock.calls[1][1].signal
    expect(bSignal.aborted).toBe(false)
    unmount()
    expect(bSignal.aborted).toBe(true)
    setError.mockClear()
    await act(async () => {
      read.resolve(response(history("A")))
      write.reject(new Error("B failed"))
      await Promise.all([loading, saving])
    })
    expect(setError).not.toHaveBeenCalled()
    expect(appendLog).not.toHaveBeenCalled()
  })

  it("sends only one state mutation while a write is pending for the same persona", async () => {
    const { result } = editor()
    vi.spyOn(window, "confirm").mockReturnValue(true)
    const write = deferred()
    request.mockReturnValueOnce(write.promise)
    act(() => result.current.setSoulMd("first"))
    let first!: Promise<boolean | undefined>
    act(() => {
      first = result.current.savePersonaStateDocs()
    })
    await act(async () => {
      await result.current.restorePersonaStateHistoryEntry("entry")
      await result.current.archivePersonaStateHistoryEntry("entry")
    })
    expect(request).toHaveBeenCalledTimes(1)
    await act(async () => {
      write.resolve(response(docs("first")))
      await first
    })
    request
      .mockResolvedValueOnce(response(docs("restored")))
      .mockResolvedValueOnce(response(history("fresh")))
    await act(async () => {
      await result.current.restorePersonaStateHistoryEntry("entry")
    })
    expect(result.current.soulMd).toBe("restored")
  })

  it.each(["save", "history"] as const)(
    "refreshes history opened during a save when %s resolves first",
    async (first) => {
      const { result } = editor()
      const write = deferred(),
        oldHistory = deferred()
      request
        .mockReturnValueOnce(write.promise)
        .mockReturnValueOnce(oldHistory.promise)
        .mockResolvedValueOnce(response(history("after save")))
      act(() => result.current.setSoulMd("submitted"))
      let saving!: Promise<boolean | undefined>, reading!: Promise<boolean>
      act(() => {
        saving = result.current.savePersonaStateDocs()
        reading = result.current.loadPersonaStateHistory()
      })
      const releaseSave = async () => {
        write.resolve(response(docs("acknowledged")))
        await saving
      }
      const releaseHistory = async () => {
        oldHistory.resolve(response(history("before save")))
        await reading
      }
      await act(async () => {
        if (first === "save") {
          await releaseSave()
          await releaseHistory()
        } else {
          await releaseHistory()
          await releaseSave()
        }
      })
      expect(result.current.personaStateHistory).toEqual(history("after save").entries)
    }
  )
})
