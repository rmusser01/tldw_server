import React from "react"
import { useTranslation } from "react-i18next"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import type { NativeHistoryOwnerV1 } from "@/services/chat-history-selection"
import {
  shareableCharacterStates,
  subscribeVisualHosts
} from "@/services/character-visual-state"
import {
  tldwClient,
  type PersonaProfileSummary
} from "@/services/tldw/TldwApiClient"
import { permitVisualStates } from "@/services/visual-state-permission"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { useStoreMessageOption } from "@/store/option"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import {
  linkShellCharacter,
  useShellCharacterBinding,
  verifyVisualTarget
} from "./shellCharacterBinding"

const OptionsShell = React.lazy(() => import("./BuddyShellHost"))
type Address = { conversationId: string; characterId: string }

export default function CharacterReactionSettings(address: Address) {
  const selection = useHistorySelectionContext()
  const owner = selection?.owner
  const session = selection?.view?.view_session_id
  const attached = useBuddyManagementStore((s) => s.attached)
  if (
    !session ||
    !owner ||
    owner.kind !== "native" ||
    owner.scope?.type === "workspace" ||
    owner.documentTarget ||
    owner.conversation_id !== address.conversationId ||
    !owner.validate_lease()
  )
    return null
  const ownerKey = chatDraftOwnerKey(owner.request_scope)
  return (
    <ReactionPanel
      key={JSON.stringify([
        ownerKey,
        session,
        address.conversationId,
        address.characterId,
        attached
      ])}
      {...address}
      ownerKey={ownerKey}
      owner={owner}
      attached={attached}
      inView={() => {
        const current = selection.getCurrent()
        return (
          current.owner === owner &&
          current.view?.view_session_id === session &&
          current.view.conversation_id === address.conversationId
        )
      }}
    />
  )
}

function ReactionPanel({
  owner,
  ownerKey,
  conversationId,
  characterId,
  attached,
  inView
}: Address & {
  owner: NativeHistoryOwnerV1
  ownerKey: string
  attached: boolean
  inView: () => boolean
}) {
  const { t } = useTranslation("playground")
  const [profiles, setProfiles] = React.useState<
    PersonaProfileSummary[] | null
  >(null)
  const [id, setId] = React.useState("")
  const [pending, setPending] = React.useState(false)
  const [error, setError] = React.useState(false)
  const [sharing, setSharing] = React.useState(false)
  const link = useShellCharacterBinding()
  const linked =
    link?.ownerKey === ownerKey &&
    link.conversationId === conversationId &&
    link.characterId === characterId &&
    link.isCurrent()
  const selected = useStoreMessageOption((s) => s.selectedModel)
  const revision = useStoreMessageOption((s) => s.selectedModelRevision)
  const model = parseProviderQualifiedModelSelection(selected)
  const names = React.useSyncExternalStore(
    subscribeVisualHosts,
    () =>
      shareableCharacterStates(ownerKey, conversationId, characterId).join(
        ", "
      ),
    () => ""
  )
  const request = React.useRef<AbortController | null>(null)
  const unlink = React.useRef<(() => void) | null>(null)
  const revoke = React.useRef<(() => void) | null>(null)
  function stopSharing() {
    revoke.current?.()
    revoke.current = null
    setSharing(false)
  }
  React.useLayoutEffect(() => {
    const controller = new AbortController()
    request.current = controller
    setPending(false)
    setId("")
    setProfiles(null)
    return () => {
      controller.abort()
      revoke.current?.()
      unlink.current?.()
      unlink.current = null
    }
  }, [owner])
  React.useLayoutEffect(() => {
    setSharing(false)
    return () => {
      revoke.current?.()
      revoke.current = null
    }
  }, [owner, names, revision, selected, link?.revision])
  async function perform(action: "list" | "link" | "share") {
    const signal = request.current?.signal
    if (
      !signal ||
      signal.aborted ||
      pending ||
      !inView() ||
      !owner.validate_lease()
    )
      return
    const options = { requestScope: owner.request_scope, signal }
    const isCurrent = () => {
      const state = useStoreMessageOption.getState()
      return (
        !signal.aborted &&
        inView() &&
        owner.validate_lease() &&
        !state.temporaryChat &&
        state.serverChatId === conversationId &&
        String(state.serverChatAssistantId ?? state.serverChatCharacterId) ===
          characterId &&
        (state.serverChatAssistantKind == null ||
          state.serverChatAssistantKind === "character")
      )
    }
    const target = { owner, ownerKey, conversationId, characterId, isCurrent }
    setError(false)
    setPending(true)
    try {
      if (action === "list") {
        const list = await tldwClient.listPersonaProfiles(options)
        if (isCurrent())
          setProfiles(list.filter((p) => p.buddy_summary?.has_buddy))
        return
      }
      const chat = await tldwClient.getChat(conversationId, {
        ...options,
        scope: owner.scope
      })
      if (!isCurrent()) return
      verifyVisualTarget(target, chat)
      if (action === "link") {
        const profile = await tldwClient.getPersonaProfile(id, options)
        if (isCurrent())
          unlink.current = linkShellCharacter(target, id, chat, profile)
      } else {
        const stillSelected = () =>
          isCurrent() &&
          useStoreMessageOption.getState().selectedModel === selected &&
          useStoreMessageOption.getState().selectedModelRevision === revision
        if (
          !stillSelected() ||
          !names ||
          shareableCharacterStates(ownerKey, conversationId, characterId).join(
            ", "
          ) !== names
        )
          return
        revoke.current = permitVisualStates(
          { ...target, isCurrent: stillSelected },
          names.split(", "),
          model.modelId.replace(/^tldw:/, "")
        )
        setSharing(true)
      }
    } catch {
      if (isCurrent()) setError(true)
    } finally {
      if (!signal.aborted) setPending(false)
    }
  }
  // Snapshot forks have a saved Roleplay actor but no live card to select for native Chat.
  const supported =
    characterId !== "snapshot:" + conversationId &&
    model.provider === "openai" &&
    /^gpt-(?:4o(?:-mini)?|4\.1(?:-mini|-nano)?)(?:-\d{4}-\d{2}-\d{2})?$/.test(
      model.modelId.replace(/^tldw:/, "")
    )
  return (
    <>
      {linked && window.location.protocol.endsWith("-extension:") && (
        <React.Suspense fallback={null}>
          <OptionsShell root="web" />
        </React.Suspense>
      )}
      <details
        className="mx-auto mb-2 w-full max-w-5xl px-4 text-sm"
        onToggle={(e) => {
          if (e.currentTarget.open && !attached && !profiles && !linked)
            void perform("list")
        }}
      >
        <summary className="cursor-pointer text-text-muted">
          {t("buddyReactions.title", "Avatar reactions")}
        </summary>
        <div className="mt-2 flex flex-col items-start gap-2 rounded-lg border border-border p-3">
          <p>
            {t(
              "buddyReactions.lifetime",
              "Only for this chat until you leave or reload."
            )}
          </p>
          {attached ? (
            <p>
              {t(
                "buddyReactions.attached",
                "Your attached avatar takes priority over linked artwork."
              )}
            </p>
          ) : linked ? (
            <button
              className="underline"
              type="button"
              disabled={pending}
              onClick={() => {
                stopSharing()
                unlink.current?.()
                unlink.current = null
              }}
            >
              {t("buddyReactions.unlink", "Unlink artwork")}
            </button>
          ) : (
            <div className="flex flex-wrap items-center gap-3">
              <label>
                {t("buddyReactions.artwork", "Character artwork")}{" "}
                <select
                  className="rounded border border-border bg-background p-1"
                  value={id}
                  disabled={pending}
                  onChange={(e) => setId(e.target.value)}
                >
                  <option value="">
                    {profiles?.length === 0
                      ? t(
                          "buddyReactions.empty",
                          "No characters have avatar artwork"
                        )
                      : t("buddyReactions.choose", "Choose character artwork")}
                  </option>
                  {profiles?.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name || p.buddy_summary?.persona_name || p.id}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="underline disabled:opacity-50"
                type="button"
                disabled={pending || !id}
                onClick={() => void perform("link")}
              >
                {t("buddyReactions.link", "Link artwork")}
              </button>
            </div>
          )}
          {names && supported && (
            <>
              <p>
                {t(
                  "buddyReactions.notice",
                  "Native Chat uses its own prompt and your selected model. The provider and cost may differ from saved Roleplay. Your server receives these names with each eligible message and may share them with its configured OpenAI provider."
                )}
              </p>
              <p className="break-all font-mono">
                {model.modelId} · {names}
              </p>
              <label>
                <input
                  type="checkbox"
                  checked={sharing}
                  disabled={pending}
                  onChange={(e) => {
                    if (e.target.checked) void perform("share")
                    else stopSharing()
                  }}
                />{" "}
                {sharing
                  ? t(
                      "buddyReactions.active",
                      "Native streaming active. Stop sharing to return to saved Roleplay."
                    )
                  : t(
                      "buddyReactions.share",
                      "Use native streaming and share expressions"
                    )}
              </label>
            </>
          )}
          {error && (
            <p role="alert">
              {t(
                "buddyReactions.error",
                "Could not verify this chat or artwork. Reopen Avatar reactions to try again."
              )}
            </p>
          )}
        </div>
      </details>
    </>
  )
}
