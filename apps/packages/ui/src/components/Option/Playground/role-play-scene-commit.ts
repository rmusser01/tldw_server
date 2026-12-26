import {
  getActorSceneForChat,
  saveActorSettingsForChat,
  type ActorSceneRecord
} from "@/services/actor-settings"
import type { ActorAppliedScene } from "@/store/actor"
import type { ActorSettings } from "@/types/actor"
import type { ActorSettingsTarget } from "@/utils/actor-settings-target"
import { summarizeRolePlayScene } from "./role-play-scene"

export type SceneSaveProgress = {
  historyId: string | null
  serverChatId: string | null
  expectedRecord: ActorSceneRecord | null | undefined
  savedScene?: ActorSceneRecord
}

export class SceneActivationError extends Error {}

/** A local write and publishing the scene to the current view can succeed independently. */
export async function commitRolePlayScene(
  progress: SceneSaveProgress,
  target: ActorSettingsTarget,
  settings: ActorSettings,
  isCurrent: () => boolean,
  activate: (scene: ActorAppliedScene) => boolean
): Promise<boolean> {
  if (!isCurrent() || !target.isCurrent()) return false
  const saved = progress.savedScene
  if (saved && JSON.stringify(saved.value) === JSON.stringify(settings)) {
    // A later writer may own the same address. Never publish stale cached content.
    const read = await getActorSceneForChat({
      target,
      validate_lease: isCurrent
    })
    if (!isCurrent() || !target.isCurrent()) return false
    if (JSON.stringify(read.originalRecord) !== JSON.stringify(saved))
      throw new Error("actor_settings_changed")
  } else {
    const written = await saveActorSettingsForChat({
      historyId: progress.historyId,
      serverChatId: progress.serverChatId,
      settings,
      target,
      expectedRecord: progress.expectedRecord,
      validate_lease: isCurrent,
      onSaved: (record) => {
        progress.savedScene = record
        progress.expectedRecord = record
      }
    })
    if (!isCurrent() || !target.isCurrent()) return false
    if (!written) throw new Error("actor_settings_save_failed")
  }
  const preview = summarizeRolePlayScene(settings)
  const active = activate({
    target,
    settings,
    preview: preview.prompt,
    tokenCount: preview.tokenCount
  })
  if (!isCurrent() || !target.isCurrent()) return false
  if (!active) throw new SceneActivationError()
  return true
}
