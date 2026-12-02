import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const { connectListeners, runtimeMessageListeners, storageChangeListeners, alarmListeners, startupListeners } = vi.hoisted(() => ({
  connectListeners: new Set<(port: any) => void>(),
  runtimeMessageListeners: new Set<(message: unknown) => void>(),
  storageChangeListeners: new Set<(changes: unknown, areaName: string) => void>(),
  alarmListeners: new Set<(alarm: { name: string }) => void>(),
  startupListeners: new Set<() => void>()
}))

const storageState = vi.hoisted(() => ({
  tldwConfig: {
    serverUrl: "http://localhost:8000",
    authMode: "single-user",
    apiKey: "test-key",
    credentialSource: "manual",
    apiKeyPersistence: "device",
    apiKeyServerOrigin: "http://localhost:8000"
  } as Record<string, unknown>,
  cookieSessionConfig: null as Record<string, unknown> | null,
  sessionCredential: null as Record<string, unknown> | null
}))

vi.hoisted(() => {
  Object.defineProperty(globalThis, "defineBackground", {
    configurable: true,
    value: (options: unknown) => options
  })
  return {}
})

vi.mock("@/utils/safe-storage", () => ({
  safeStorageSerde: {
    serialize: (value: unknown) => value,
    deserialize: (value: unknown) => value
  },
  createSafeStorage: (options?: { area?: string }) => ({
    get: async (key: string) => {
      if (options?.area === "session") {
        return key === "tldwManualSessionApiKey"
          ? storageState.sessionCredential
          : undefined
      }
      if (key === "tldwConfig") return storageState.tldwConfig
      if (key === "tldwCookieSessionConfig") {
        return storageState.cookieSessionConfig
      }
      return undefined
    },
    set: vi.fn()
  })
}))

vi.mock("@/entries/shared/background-init", () => ({
  MODEL_WARM_ALARM_NAME: "model-warm",
  initBackground: vi.fn(async () => {})
}))

vi.mock("@/entries/shared/notification-subscription", () => ({
  startNotificationSubscription: vi.fn(async () => {})
}))

vi.mock("wxt/browser", () => ({
  browser: {
    runtime: {
      id: "extension-id",
      getURL: (path: string) => `chrome-extension://extension-id${path}`,
      sendMessage: vi.fn(async () => ({ handled: true })),
      onConnect: {
        addListener: (listener: (port: any) => void) => {
          connectListeners.add(listener)
        },
        removeListener: (listener: (port: any) => void) => {
          connectListeners.delete(listener)
        }
      },
      onMessage: {
        addListener: (listener: (message: unknown) => void) => {
          runtimeMessageListeners.add(listener)
        },
        removeListener: (listener: (message: unknown) => void) => {
          runtimeMessageListeners.delete(listener)
        }
      },
      onStartup: {
        addListener: (listener: () => void) => {
          startupListeners.add(listener)
        }
      }
    },
    storage: {
      local: {
        get: vi.fn(async () => ({})),
        set: vi.fn(async () => {})
      },
      session: {
        get: vi.fn(async () => ({})),
        set: vi.fn(async () => {})
      },
      onChanged: {
        addListener: (
          listener: (changes: unknown, areaName: string) => void
        ) => {
          storageChangeListeners.add(listener)
        },
        removeListener: (listener: (changes: unknown, areaName: string) => void) => {
          storageChangeListeners.delete(listener)
        }
      }
    },
    alarms: {
      clear: vi.fn(async () => true),
      create: vi.fn(async () => {}),
      onAlarm: {
        addListener: (listener: (alarm: { name: string }) => void) => {
          alarmListeners.add(listener)
        }
      }
    },
    tabs: {
      create: vi.fn()
    },
    action: {
      onClicked: {
        addListener: vi.fn()
      }
    },
    contextMenus: {
      create: vi.fn(),
      removeAll: vi.fn(),
      onClicked: {
        addListener: vi.fn()
      }
    },
    commands: {
      onCommand: {
        addListener: vi.fn()
      }
    },
    i18n: {
      getMessage: (key: string) => key
    }
  }
}))

class MockWebSocket {
  static OPEN = 1
  static CLOSED = 3
  static instances: MockWebSocket[] = []

  readyState = 0
  binaryType = "blob"
  sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string | ArrayBuffer }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: (() => void) | null = null

  constructor(public url: string) {
    MockWebSocket.instances.push(this)
  }

  send(payload: string) {
    this.sent.push(payload)
  }

  open() {
    this.readyState = MockWebSocket.OPEN
    this.onopen?.()
  }

  close() {
    this.readyState = MockWebSocket.CLOSED
    this.onclose?.()
  }
}

type RuntimePortHarness = {
  messages: unknown[]
  postMessage: (message: unknown) => void
  disconnect: () => void
}

const connectRuntimePort = (name: string): RuntimePortHarness => {
  const inboundListeners = new Set<(message: unknown) => void>()
  const disconnectListeners = new Set<() => void>()
  const messages: unknown[] = []
  const port = {
    name,
    sender: { id: "extension-id" },
    postMessage: (message: unknown) => {
      messages.push(message)
    },
    onMessage: {
      addListener: (listener: (message: unknown) => void) => {
        inboundListeners.add(listener)
      },
      removeListener: (listener: (message: unknown) => void) => {
        inboundListeners.delete(listener)
      }
    },
    onDisconnect: {
      addListener: (listener: () => void) => {
        disconnectListeners.add(listener)
      }
    },
    disconnect: () => {
      for (const listener of disconnectListeners) listener()
    }
  }

  for (const listener of connectListeners) listener(port)

  return {
    messages,
    postMessage: (message: unknown) => {
      for (const listener of inboundListeners) listener(message)
    },
    disconnect: port.disconnect
  }
}

import background from "@/entries/background"

describe("background STT audio protocol", () => {
  let windowDescriptor: PropertyDescriptor | undefined

  beforeEach(() => {
    connectListeners.clear()
    runtimeMessageListeners.clear()
    storageChangeListeners.clear()
    alarmListeners.clear()
    startupListeners.clear()
    MockWebSocket.instances = []
    storageState.tldwConfig = {
      serverUrl: "http://localhost:8000",
      authMode: "single-user",
      apiKey: "test-key",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "http://localhost:8000"
    }
    storageState.cookieSessionConfig = null
    storageState.sessionCredential = null
    ;(globalThis as any).WebSocket = MockWebSocket
    windowDescriptor = Object.getOwnPropertyDescriptor(globalThis, "window")
    Object.defineProperty(globalThis, "window", {
      configurable: true,
      value: undefined
    })
    background.main()
  })

  afterEach(() => {
    if (windowDescriptor) {
      Object.defineProperty(globalThis, "window", windowDescriptor)
    } else {
      delete (globalThis as any).window
    }
  })

  it("sends captions config before reporting STT open and wraps audio as JSON", async () => {
    const port = connectRuntimePort("tldw:stt")

    port.postMessage({ action: "connect" })
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(1))

    const ws = MockWebSocket.instances[0]
    expect(ws.url).toBe("ws://localhost:8000/api/v1/audio/stream/transcribe")

    ws.open()

    expect(JSON.parse(ws.sent[0])).toMatchObject({ type: "auth" })
    expect(JSON.parse(ws.sent[1])).toMatchObject({
      type: "config",
      protocol_version: 1,
      mode: "captions",
      audio_format: "pcm16",
      sample_rate: 16000,
      channels: 1
    })
    expect(port.messages.at(-1)).toEqual({ event: "open" })

    port.postMessage({ action: "audio", data: new Uint8Array([0, 0]).buffer })

    expect(JSON.parse(ws.sent[2])).toMatchObject({
      type: "audio",
      data: "AAA="
    })
  })

  it("encodes multi-slice audio frames with chunked base64 unchanged on the wire", async () => {
    const port = connectRuntimePort("tldw:stt")

    port.postMessage({ action: "connect" })
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(1))

    const ws = MockWebSocket.instances[0]
    ws.open()

    // 8193 + 300 bytes spans the 8 KB conversion seam in utils/compress.ts.
    const bytes = new Uint8Array(8493)
    for (let i = 0; i < bytes.length; i++) {
      bytes[i] = (i * 31 + 7) & 0xff
    }
    let binary = ""
    for (let i = 0; i < bytes.length; i++) {
      binary += String.fromCharCode(bytes[i])
    }

    port.postMessage({ action: "audio", data: bytes.buffer })

    expect(JSON.parse(ws.sent[2])).toEqual({
      type: "audio",
      data: globalThis.btoa(binary)
    })
  })

  it.each(["auth", "config"])("closes the STT socket when sending the initial %s frame fails", async (failedFrame) => {
    const port = connectRuntimePort("tldw:stt")
    port.postMessage({ action: "connect" })
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(1))

    const ws = MockWebSocket.instances[0]
    const send = ws.send.bind(ws)
    vi.spyOn(ws, "send").mockImplementation((payload) => {
      if (JSON.parse(payload).type === failedFrame) throw new Error("Socket send failed")
      send(payload)
    })
    ws.open()

    expect(port.messages).toContainEqual(expect.objectContaining({ event: "error" }))
    expect(port.messages).not.toContainEqual({ event: "open" })
    expect(ws.readyState).toBe(MockWebSocket.CLOSED)
  })

  it("uses matching extension session auth in the STT first frame and ignores cookie markers", async () => {
    storageState.tldwConfig = {
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    storageState.cookieSessionConfig = {
      serverUrl: "http://localhost",
      authMode: "single-user",
      authSource: "cookie-session"
    }
    storageState.sessionCredential = {
      apiKey: "stt-session-key",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    const port = connectRuntimePort("tldw:stt")

    port.postMessage({ action: "connect" })
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(1))

    const ws = MockWebSocket.instances[0]
    expect(ws.url).toBe("wss://api.example.test/api/v1/audio/stream/transcribe")
    ws.open()

    expect(JSON.parse(ws.sent[0])).toEqual({
      type: "auth",
      token: "stt-session-key"
    })
    expect(storageState.tldwConfig).not.toHaveProperty("apiKey")
  })
})
