import { afterEach, beforeEach, describe, expect, it } from "vitest"
import {
  buildWatchlistsRunWebSocketConnection,
  buildWatchlistsRunWebSocketUrl,
  parseWatchlistsRunStreamPayload
} from "../watchlists-stream"

describe("buildWatchlistsRunWebSocketUrl", () => {
  const originalDeploymentMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
  const originalWindow = globalThis.window

  beforeEach(() => {
    Object.defineProperty(globalThis, "window", {
      value: {
        location: {
          origin: "http://127.0.0.1:8080",
          protocol: "http:"
        }
      },
      configurable: true
    })
  })

  afterEach(() => {
    if (originalDeploymentMode === undefined) {
      delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    } else {
      process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = originalDeploymentMode
    }
    Object.defineProperty(globalThis, "window", {
      value: originalWindow,
      configurable: true
    })
  })

  it("uses the webui origin for quickstart websocket urls", () => {
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"

    const url = buildWatchlistsRunWebSocketUrl(
      {
        serverUrl: "http://127.0.0.1:8000/",
        authMode: "single-user",
        apiKey: "abc123",
        accessToken: ""
      },
      42
    )

    expect(url).toBe(
      "ws://127.0.0.1:8080/api/v1/watchlists/runs/42/stream?api_key=abc123"
    )
  })

  it("uses a secret-free page-origin url for cookie sessions", () => {
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"
    const url = buildWatchlistsRunWebSocketUrl(
      {
        serverUrl: "https://remote.example.test",
        authMode: "single-user",
        authSource: "cookie-session",
        apiKey: "stale-key",
        accessToken: "stale-token"
      },
      42
    )

    expect(url).toBe(
      "ws://127.0.0.1:8080/api/v1/watchlists/runs/42/stream"
    )
  })

  it("builds api-key websocket url for single-user mode", () => {
    const url = buildWatchlistsRunWebSocketUrl(
      {
        serverUrl: "http://127.0.0.1:8000/",
        authMode: "single-user",
        apiKey: "abc123",
        accessToken: ""
      },
      42
    )

    expect(url).toBe(
      "ws://127.0.0.1:8000/api/v1/watchlists/runs/42/stream?api_key=abc123"
    )
  })

  it("builds token websocket url for multi-user mode", () => {
    const url = buildWatchlistsRunWebSocketUrl(
      {
        serverUrl: "https://example.com",
        authMode: "multi-user",
        apiKey: "",
        accessToken: "jwt-token"
      },
      7
    )

    expect(url).toBe(
      "wss://example.com/api/v1/watchlists/runs/7/stream?token=jwt-token"
    )
  })

  it("throws for invalid run id", () => {
    expect(() =>
      buildWatchlistsRunWebSocketUrl(
        {
          serverUrl: "https://example.com",
          authMode: "single-user",
          apiKey: "abc",
          accessToken: ""
        },
        0
      )
    ).toThrowError(/invalid run id/i)
  })
})

describe("parseWatchlistsRunStreamPayload", () => {
  it("parses snapshot payloads", () => {
    const event = parseWatchlistsRunStreamPayload({
      type: "snapshot",
      run: {
        id: 10,
        job_id: 2,
        status: "running",
        started_at: "2026-02-18T20:00:00Z",
        finished_at: null
      },
      stats: { items_found: "5", items_ingested: 3 },
      error_msg: null,
      log_tail: "line 1",
      log_truncated: true
    })

    expect(event).toEqual({
      type: "snapshot",
      run: {
        id: 10,
        job_id: 2,
        status: "running",
        started_at: "2026-02-18T20:00:00Z",
        finished_at: null
      },
      stats: { items_found: 5, items_ingested: 3 },
      error_msg: null,
      log_tail: "line 1",
      log_truncated: true
    })
  })

  it("parses run updates and log events", () => {
    expect(
      parseWatchlistsRunStreamPayload({
        type: "run_update",
        run: { id: 10, job_id: 2, status: "completed" },
        stats: { items_ingested: 8 }
      })
    ).toEqual({
      type: "run_update",
      run: { id: 10, job_id: 2, status: "completed", started_at: null, finished_at: null },
      stats: { items_ingested: 8 },
      error_msg: null
    })

    expect(
      parseWatchlistsRunStreamPayload({
        type: "log",
        text: "processed 5 items"
      })
    ).toEqual({
      type: "log",
      text: "processed 5 items"
    })
  })

  it("rejects malformed payloads", () => {
    expect(parseWatchlistsRunStreamPayload(null)).toBeNull()
    expect(parseWatchlistsRunStreamPayload({ type: "snapshot", run: {} })).toBeNull()
    expect(parseWatchlistsRunStreamPayload({ type: "log", text: 10 })).toBeNull()
  })

  it("preserves structured stats like source_statuses, filters_actions, and audio fields", () => {
    const sourceStatuses = [
      { source_id: 1, name: "Feed A", status: "ok", items_found: 4, items_ingested: 2 },
      { source_id: 2, name: "Feed B", status: "error:403", error: "HTTP 403", items_found: 0, items_ingested: 0 }
    ]
    const filtersActions = { include: 2, exclude: 1, flag: 0 }
    const audio = { status: "running", task_id: "audio-task-9" }

    const snapshot = parseWatchlistsRunStreamPayload({
      type: "snapshot",
      run: { id: 12, job_id: 3, status: "partial" },
      stats: {
        items_found: "4",
        items_ingested: 2,
        source_errors: 1,
        source_statuses: sourceStatuses,
        filters_actions: filtersActions,
        audio_briefing_task_id: "audio-task-9",
        audio,
        partial: true,
        last_error: null
      }
    })

    expect(snapshot).toEqual({
      type: "snapshot",
      run: { id: 12, job_id: 3, status: "partial", started_at: null, finished_at: null },
      stats: {
        items_found: 4,
        items_ingested: 2,
        source_errors: 1,
        source_statuses: sourceStatuses,
        filters_actions: filtersActions,
        audio_briefing_task_id: "audio-task-9",
        audio,
        partial: true,
        last_error: null
      },
      error_msg: null,
      log_tail: null,
      log_truncated: false
    })

    const update = parseWatchlistsRunStreamPayload({
      type: "run_update",
      run: { id: 12, job_id: 3, status: "partial" },
      stats: {
        items_ingested: 2,
        source_statuses: sourceStatuses,
        audio_briefing_task_id: "audio-task-9"
      }
    })

    expect(update).toEqual({
      type: "run_update",
      run: { id: 12, job_id: 3, status: "partial", started_at: null, finished_at: null },
      stats: {
        items_ingested: 2,
        source_statuses: sourceStatuses,
        audio_briefing_task_id: "audio-task-9"
      },
      error_msg: null
    })
  })
})

describe("buildWatchlistsRunWebSocketConnection", () => {
  it("builds secret-free url with bearer subprotocol for single-user and multi-user", () => {
    expect(
      buildWatchlistsRunWebSocketConnection(
        {
          serverUrl: "http://127.0.0.1:8000/",
          authMode: "single-user",
          apiKey: "key-123",
          accessToken: ""
        },
        42
      )
    ).toEqual({
      url: "ws://127.0.0.1:8000/api/v1/watchlists/runs/42/stream",
      protocols: ["bearer", "key-123"]
    })

    expect(
      buildWatchlistsRunWebSocketConnection(
        {
          serverUrl: "https://example.com",
          authMode: "multi-user",
          apiKey: "",
          accessToken: "jwt-xyz"
        },
        9
      )
    ).toEqual({
      url: "wss://example.com/api/v1/watchlists/runs/9/stream",
      protocols: ["bearer", "jwt-xyz"]
    })
  })
})
