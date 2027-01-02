import React from "react"
import { renderToStaticMarkup } from "react-dom/server"
import common from "@/assets/locale/en/common.json"
import { describe, expect, it, vi } from "vitest"
import {
  normalizeNotificationConfig,
  patchNotificationApi
} from "../antd-notification-compat"

describe("antd notification compatibility helpers", () => {
  it("translates raw error codes in titles and descriptions without changing ordinary notifications", () => {
    const error = vi.fn()
    const open = vi.fn()
    const info = vi.fn()
    const api = { error, open, info }
    patchNotificationApi(api)
    const code = "request_config_scope_changed"
    const recovery = common.requestError.scopeChanged
    api.error({ message: code })
    api.error({ description: code })
    api.open({ type: "error", title: "Save failed", description: code })
    api.info({ title: code })
    expect(error).toHaveBeenCalledWith({ title: recovery })
    expect(error).toHaveBeenCalledWith({ description: recovery })
    expect(open).toHaveBeenCalledWith({ type: "error", title: "Save failed", description: recovery })
    expect(info).toHaveBeenCalledWith({ title: code })
  })

  it("maps only recognized error codes without applying action-specific advice to unrelated failures", () => {
    const title = "server_chat_not_found"
    const description = "notes_provenance_version_conflict"
    const copy = common.requestError
    expect(normalizeNotificationConfig({ title, description }, "error")).toEqual({
      title: copy.checkChatAvailability, description: copy.reviewSyncCopies
    })
    expect(normalizeNotificationConfig({ type: "error", message: "sync_v2_chat_restore_not_supported" }))
      .toEqual({ type: "error", title: copy.chatRestoreSyncUnavailable })
    expect(normalizeNotificationConfig({ title, description }, "info")).toEqual({ title, description })
    expect(normalizeNotificationConfig({ title: "sync_server_origin_materialization_failed" }, "error"))
      .toEqual({ title: copy.reviewSyncCopies })
    expect(normalizeNotificationConfig({ title: "chat_settings_device_save_failed" }, "error"))
      .toEqual({ title: copy.settingsDeviceFailed })
    for (const text of ["Save failed. Check the server.", "unknown_code", "Try again after rate_limited"]) {
      expect(normalizeNotificationConfig({ title: text }, "error")).toEqual({ title: text })
    }
  })

  it("maps deprecated message field to title", () => {
    expect(
      normalizeNotificationConfig({
        message: "Done",
        description: "Saved"
      })
    ).toEqual({
      title: "Done",
      description: "Saved"
    })
  })

  it("drops deprecated message field when title already exists", () => {
    expect(
      normalizeNotificationConfig({
        title: "Already set",
        message: "Legacy",
        description: "Details"
      })
    ).toEqual({
      title: "Already set",
      description: "Details"
    })
  })

  it("patches notification methods idempotently", () => {
    const open = vi.fn()
    const success = vi.fn()
    const api = { open, success }

    patchNotificationApi(api)
    patchNotificationApi(api)

    api.open({ message: "Hello" })
    api.success({ message: "Success" })

    expect(open).toHaveBeenCalledWith({ title: "Hello" })
    expect(success).toHaveBeenCalledWith({ title: "Success" })
  })
})

it.each(["message", "title"])("renders a localized %s resource label through the real React renderer", field => {
  const config = Object.freeze({ [field]: common.error, description: "Your draft is still here." })
  const normalized = normalizeNotificationConfig(config) as { title: React.ReactNode }
  expect(renderToStaticMarkup(React.createElement("div", null, normalized.title))).toBe("<div>Error</div>")
  expect(config[field]).toBe(common.error)
})
it("preserves explicit rich React titles and does not extract labels from React elements", () => {
  const title = React.createElement("span", { title: "Saved" }, "Saved")
  const normalized = normalizeNotificationConfig({ title, message: common.error }) as { title: React.ReactNode }
  expect(normalized.title).toBe(title)
  expect(renderToStaticMarkup(React.createElement("div", null, normalized.title))).toBe('<div><span title="Saved">Saved</span></div>')
})
