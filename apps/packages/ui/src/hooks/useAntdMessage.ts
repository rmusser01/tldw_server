import * as antd from "antd"
import type { ArgsProps, MessageInstance, MessageType, NoticeType, TypeOpen } from "antd/es/message/interface"
import { useMemo, type ReactNode } from "react"
import { useAnnounce } from "./useAnnounce"
import { toastErrorCopy } from "@/utils/toast-error-copy"

export type AnnouncedMessageOptions = ArgsProps & {
  /** Spoken text for rich content. Use an empty string when inline status announces the result. */
  announcement?: string
}

type Outcome = Exclude<NoticeType, "loading">
type OutcomeOpen = (content: ReactNode | AnnouncedMessageOptions, ...args: [
  duration?: Parameters<TypeOpen>[1], onClose?: Parameters<TypeOpen>[2]
]) => MessageType
type AnnouncingMessageInstance = Omit<MessageInstance, Outcome | "open"> &
  Record<Outcome, OutcomeOpen> & { open(options: AnnouncedMessageOptions): MessageType }

const separateAnnouncement = ({ announcement, ...options }: AnnouncedMessageOptions, kind = options.type) => {
  if (kind === "error") {
    options.content = toastErrorCopy(options.content)
    announcement = toastErrorCopy(announcement)
  }
  return { options, spoken: announcement ?? options.content }
}

export const useAnnouncingMessage = (base: MessageInstance = resolveStaticMessage()): AnnouncingMessageInstance => {
  const announce = useAnnounce()

  return useMemo(() => {
    const speak = (kind: NoticeType | undefined, content: unknown) => {
      if (kind !== "loading" && typeof content === "string" && content.trim()) {
        announce(content, kind === "error" ? "assertive" : "polite")
      }
    }

    const outcome = (kind: Outcome): OutcomeOpen => (content, ...args) => {
      const display = kind === "error" ? toastErrorCopy(content) : content
      const { options, spoken } = display && typeof display === "object" && "content" in display
        ? separateAnnouncement(display, kind)
        : { options: display, spoken: display }
      const handle = base[kind](options, ...args)
      speak(kind, spoken)
      return handle
    }

    return {
      info: outcome("info"),
      success: outcome("success"),
      warning: outcome("warning"),
      error: outcome("error"),
      open(config) {
        const { options, spoken } = separateAnnouncement(config)
        const handle = base.open(options)
        speak(options.type, spoken)
        return handle
      },
      loading: (...args) => base.loading(...args),
      destroy: (key) => base.destroy(key)
    }
  }, [announce, base])
}

const resolveAntdApp = (): typeof antd.App | undefined => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "App") ? antd.App : undefined
  } catch {
    return undefined
  }
}

const resolveStaticMessage = (): MessageInstance => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "message")
      ? antd.message
      : ({} as MessageInstance)
  } catch {
    return {} as MessageInstance
  }
}

const antdApp = resolveAntdApp()
const useAntdAppSafe: () => Partial<ReturnType<typeof antd.App.useApp>> =
  typeof antdApp?.useApp === "function"
    ? antdApp.useApp
    : () => ({})

export const useAntdMessage = (): AnnouncingMessageInstance => {
  const app = useAntdAppSafe()
  const appMessage = app?.message as Partial<MessageInstance> | undefined
  const base = (
    appMessage &&
    typeof appMessage.open === "function" &&
    typeof appMessage.success === "function" &&
    typeof appMessage.error === "function"
  ) ? appMessage as MessageInstance : resolveStaticMessage()

  return useAnnouncingMessage(base)
}
