import { CHAT_PATH, CHAT_WORKSPACE_PATH, isChatWorkspaceMode } from "@/routes/route-paths"

export type HeaderActionPolicy = {
  showChatSessionActions: boolean
  showChatTitle: boolean
  showSessionModeBadge: boolean
  showShareConversation: boolean
}

const normalizePathname = (pathname: string): string => {
  const trimmed = pathname.trim()
  if (!trimmed || trimmed === "/") return "/"
  const withoutTrailingSlashes = trimmed.replace(/\/+$/, "")
  return withoutTrailingSlashes || "/"
}

export const isChatWorkspaceRoute = (pathname: string, search: string): boolean =>
  normalizePathname(pathname) === CHAT_PATH && isChatWorkspaceMode(search)

export const getChatWorkspaceRouteKey = (pathname: string, search: string): string | null => {
  if (!isChatWorkspaceRoute(pathname, search)) return null
  const targets = new URLSearchParams(search).getAll("workspace")
  const target = targets.length === 1 ? targets[0].trim() : ""
  return target ? `${CHAT_WORKSPACE_PATH}:${target}` : CHAT_WORKSPACE_PATH
}

export const isMainChatRoute = (pathname: string, search = ""): boolean =>
  normalizePathname(pathname) === CHAT_PATH && !isChatWorkspaceMode(search)

export const getHeaderActionPolicy = (pathname: string, search = ""): HeaderActionPolicy => {
  const chatRoute = isMainChatRoute(pathname, search)
  return {
    showChatSessionActions: chatRoute,
    showChatTitle: chatRoute,
    showSessionModeBadge: chatRoute,
    showShareConversation: chatRoute,
  }
}
