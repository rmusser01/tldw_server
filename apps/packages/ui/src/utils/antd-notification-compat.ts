import { notification as staticNotification } from "antd"
import { toastErrorCopy } from "./toast-error-copy"

type NotificationMethod = "open" | "success" | "info" | "warning" | "error"

const METHOD_PATCH_MARKER = "__tldwTitleCompatPatched"

export const normalizeNotificationConfig = (config: unknown, method: NotificationMethod = "open") => {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    return config
  }

  const typed = config as Record<string, unknown>
  const hasTitle = Object.prototype.hasOwnProperty.call(typed, "title")
  const error = method === "error" || (method === "open" && typed.type === "error")
  if (!hasTitle && !Object.prototype.hasOwnProperty.call(typed, "message")) {
    return error && "description" in typed
      ? { ...typed, description: toastErrorCopy(typed.description) }
      : config
  }
  const { message, ...rest } = typed
  const title = hasTitle ? rest.title : message
  // Nested locale resources use label; passing the resource object crashes React.
  const label = title && typeof title === "object" && !Array.isArray(title)
    ? (title as { label?: unknown }).label : undefined
  const displayTitle = typeof label === "string" ? label : title
  if (error) {
    if ("description" in rest) rest.description = toastErrorCopy(rest.description)
    return { ...rest, title: toastErrorCopy(displayTitle) }
  }
  return { ...rest, title: displayTitle }
}

const patchNotificationMethod = (api: any, method: NotificationMethod) => {
  const original = api?.[method]
  if (typeof original !== "function" || original[METHOD_PATCH_MARKER]) {
    return
  }
  const wrapped = (config: unknown) =>
    original.call(api, normalizeNotificationConfig(config, method))
  ;(wrapped as any)[METHOD_PATCH_MARKER] = true
  api[method] = wrapped
}

export const patchNotificationApi = (api: unknown) => {
  const target = api as any
  patchNotificationMethod(target, "open")
  patchNotificationMethod(target, "success")
  patchNotificationMethod(target, "info")
  patchNotificationMethod(target, "warning")
  patchNotificationMethod(target, "error")
}

let staticCompatPatched = false

export const patchStaticAntdNotificationCompat = () => {
  if (staticCompatPatched) return
  patchNotificationApi(staticNotification)
  staticCompatPatched = true
}
