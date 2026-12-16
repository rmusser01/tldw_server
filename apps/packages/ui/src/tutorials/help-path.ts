import { isChatWorkspaceRoute } from "@/components/Layouts/header-action-policy"
import { CHAT_WORKSPACE_PATH } from "@/routes/route-paths"

/** Select the tutorial registry path without changing the launcher's route address. */
export const getTutorialHelpPath = (pathname: string, search: string): string =>
  isChatWorkspaceRoute(pathname, search) ? CHAT_WORKSPACE_PATH : pathname
