import { useMemo } from "react"
import * as antd from "antd"
import type { ArgsProps, NotificationInstance } from "antd/es/notification/interface"
import { normalizeNotificationConfig } from "@/utils/antd-notification-compat"

const resolveAntdApp = (): typeof antd.App | undefined => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "App")
      ? antd.App
      : undefined
  } catch {
    return undefined
  }
}

const resolveStaticNotification = (): NotificationInstance => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "notification")
      ? antd.notification
      : ({} as NotificationInstance)
  } catch {
    return {} as NotificationInstance
  }
}

const antdApp = resolveAntdApp()
const useAntdAppSafe: () => Partial<ReturnType<typeof antd.App.useApp>> =
  typeof antdApp?.useApp === "function"
    ? antdApp.useApp
    : () => ({})

export const useAntdNotification = (): NotificationInstance => {
  const app = useAntdAppSafe()
  const appNotification = app?.notification
  const base =
    typeof appNotification?.open === "function"
      ? appNotification
      : resolveStaticNotification()

  return useMemo(() => {
    const normalize = (config: ArgsProps, type = config.type): ArgsProps => {
      const notice = normalizeNotificationConfig(config, type) as ArgsProps
      // Ant renders its own live region. Keep routine updates polite without speaking twice.
      if (!notice.role && (type === "success" || type === "info")) {
        return { ...notice, role: "status" }
      }
      return notice
    }
    const method = (type: "success" | "info" | "warning" | "error") =>
      (config: ArgsProps) => {
        if (typeof base?.[type] === "function") {
          base[type](normalize(config, type))
        } else if (typeof base?.open === "function") {
          base.open({ ...normalize(config, type), type })
        }
      }
    return {
      open: (config: ArgsProps) => base?.open?.(normalize(config)),
      success: method("success"),
      info: method("info"),
      warning: method("warning"),
      error: method("error"),
      destroy: (key?: React.Key) => base?.destroy?.(key)
    }
  }, [base])
}
