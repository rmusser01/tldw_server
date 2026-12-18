import type { TFunction } from "i18next"

export type ToolsRowId = "sources" | "webSearch" | "instructions" | "character" | "style" | "modelTools" | "interactive"

/** A switch row's value line. `canTurnOn` is whether its switch is enabled: an option that is on can always be turned off. */
export type RowState = { value: string; canTurnOn: boolean; reason: string | null }

const savedRoleplayBlocked = (t: TFunction) =>
  t("playground:composer.tools.savedRoleplayBlocked", "A saved role-play chat can't send this. Start a new chat to use it.")

/** "2 pinned · 3 tabs", "Nothing pinned", plus "· answers only from sources" in that answer mode. */
export function sourcesValueLine(
  i: { pinned: number; tabs: number; files: number; sourcesOnly: boolean; savedRoleplay: boolean },
  t: TFunction
): { value: string; reason: string | null } {
  const parts: string[] = []
  if (i.pinned > 0) parts.push(t("playground:composer.tools.sourcesPinned", "{{count}} pinned", { count: i.pinned }))
  if (i.tabs > 0) parts.push(t("playground:composer.contextTabs", "{{count}} tabs", { count: i.tabs }))
  if (i.files > 0) parts.push(t("playground:composer.contextFiles", "{{count}} files", { count: i.files }))
  if (parts.length === 0) parts.push(t("playground:composer.tools.sourcesNone", "Nothing pinned"))
  if (i.sourcesOnly) parts.push(t("playground:composer.tools.sourcesOnly", "answers only from sources"))
  const attached = i.pinned + i.tabs + i.files > 0
  return { value: parts.join(" · "), reason: i.savedRoleplay && attached ? savedRoleplayBlocked(t) : null }
}

export function webSearchRowState(
  i: { on: boolean; sourcesOnly: boolean; savedRoleplay: boolean; unavailable?: boolean },
  t: TFunction
): RowState {
  const reason = i.unavailable
    ? t("playground:composer.tools.webSearchUnavailable", "This server doesn't offer web search")
    : i.sourcesOnly
    ? t("playground:composer.tools.webSearchSourcesOnly", "Can't search the web while answers come only from your sources")
    : i.savedRoleplay
      ? savedRoleplayBlocked(t)
      : null
  return {
    value: i.on
      ? t("playground:composer.tools.webSearchOn", "Searches the web before each answer")
      : t("playground:composer.tools.off", "Off"),
    canTurnOn: i.on || reason === null,
    reason
  }
}

/** Whether the server offers web search: null only while capabilities load; a failed load counts as no. */
export function webSearchSupport(loading: boolean, capabilities: { hasWebSearch?: boolean } | null | undefined): boolean | null {
  return loading ? null : Boolean(capabilities?.hasWebSearch)
}

export function characterValueLine(i: { name: string | null; sceneOn: boolean }, t: TFunction): string {
  if (!i.name) return t("playground:composer.tools.characterNone", "None")
  return i.sceneOn ? t("playground:composer.tools.characterSceneOn", "{{name}} · scene on", { name: i.name }) : i.name
}

export function interactiveRowState(i: { on: boolean; savedRoleplay: boolean; sending: boolean }, t: TFunction): RowState {
  const reason = i.savedRoleplay ? savedRoleplayBlocked(t) : null
  return {
    value: t("playground:composer.tools.interactiveHint", "Reply with buttons and forms where useful"),
    canTurnOn: !i.sending && (i.on || reason === null),
    reason
  }
}

export function thisChatHint(temporary: boolean, t: TFunction): string {
  return temporary
    ? t("playground:composer.tools.thisChatTemporaryHint", "Kept while this temporary chat is open")
    : t("playground:composer.tools.thisChatHint", "Saved with this conversation")
}
