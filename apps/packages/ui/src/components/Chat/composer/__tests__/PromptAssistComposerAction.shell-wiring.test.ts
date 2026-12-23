import { readFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

const uiRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../../../"
)
const source = (relativePath: string) =>
  readFileSync(path.resolve(uiRoot, relativePath), "utf8")

const composerInputSource = source(
  "src/components/Option/Playground/hooks/useComposerInput.tsx"
)
const playgroundFormSource = source(
  "src/components/Option/Playground/PlaygroundForm.tsx"
)
const sidepanelFormSource = source("src/components/Sidepanel/Chat/form.tsx")
const toolbarSource = source(
  "src/components/Option/Playground/ComposerToolbar.tsx"
)
const controlRowSource = source("src/components/Sidepanel/Chat/ControlRow.tsx")
const controlAreaSource = source(
  "src/components/Sidepanel/Chat/SidepanelComposerControlArea.tsx"
)
const queueManagementSource = source(
  "src/components/Option/Playground/hooks/usePlaygroundQueueManagement.ts"
)
const playgroundSubmitSource = source(
  "src/components/Option/Playground/hooks/usePlaygroundSubmit.ts"
)
const currentChatModelSettingsSource = source(
  "src/components/Common/Settings/CurrentChatModelSettings.tsx"
)
const modelBasicsTabSource = source(
  "src/components/Common/Settings/tabs/ModelBasicsTab.tsx"
)
const sidepanelEntrySource = source("src/entries/sidepanel/App.tsx")
const sharedSidepanelAppSource = source("src/entries/shared/sidepanel-app.tsx")
const sidepanelRouteRegistrySource = source(
  "src/routes/sidepanel-route-registry.tsx"
)
const sidepanelChatSource = source("src/routes/sidepanel-chat.tsx")
const quickChatPopoutSource = source("src/routes/option-quick-chat-popout.tsx")

const occurrences = (value: string, fragment: string) =>
  value.split(fragment).length - 1

const promptAssistConfig = (value: string) =>
  value.match(
    /const promptAssistAction = \(\s*<PromptAssistComposerAction([\s\S]*?)\/>\s*\)/
  )?.[1] ?? ""

describe("PromptAssistComposerAction real shell wiring", () => {
  it("projects the shared owner revision through Playground without a second draft", () => {
    expect(composerInputSource).toMatch(
      /const\s*\{[\s\S]*?form,[\s\S]*?messageRevision,[\s\S]*?\}\s*=\s*composerText/
    )
    expect(composerInputSource).toMatch(
      /return \{[\s\S]*messageRevision,[\s\S]*draftSaved,/
    )
    expect(
      occurrences(playgroundFormSource, "<PromptAssistComposerAction")
    ).toBe(1)
    const config = promptAssistConfig(playgroundFormSource)
    expect(config).toContain("form={form}")
    expect(config).toContain("messageRevision={messageRevision}")
    expect(config).toContain("promptAssistMutation={promptAssistMutation}")
    expect(config).toContain(
      "promptAssistSavedAttemptId={promptAssistSavedAttemptId}"
    )
    expect(config).toContain("selected_model: selectedModel")
    expect(config).toMatch(
      /provider_hint:\s*currentChatModelSettings\.apiProvider/
    )
    expect(config).toContain("promptAssistBackendKey={promptAssistBackendKey}")
    expect(config).toContain(
      "promptAssistAuthorizationRevision={promptAssistAuthorizationRevision}"
    )
    expect(config).toContain("promptAssistContextKey={promptAssistContextKey}")
    expect(playgroundFormSource).toMatch(
      /const promptAssistContextKey = serverChatId\s*\?\s*`server:\$\{serverChatId\}`\s*:\s*historyId\s*\?\s*`local:\$\{historyId\}`\s*:\s*"local:playground-draft"/
    )
    expect(config).toContain("sending={isSending}")
    expect(config).toMatch(/\bsurfaceOpen\s/)
    expect(config).toContain("narrow={isMobileViewport}")
    expect(config).toContain("onReturnFocus={textAreaFocus}")
  })

  it("passes the same existing owner and route into the narrow Sidepanel control area", () => {
    expect(sidepanelFormSource).toMatch(
      /const\s*\{[\s\S]*?form,[\s\S]*?messageRevision,[\s\S]*?textAreaFocus: promptAssistReturnFocus,[\s\S]*?draftSaved,[\s\S]*?clearDraft[\s\S]*?\}\s*=\s*useComposerText/
    )
    expect(
      occurrences(sidepanelFormSource, "<PromptAssistComposerAction")
    ).toBe(1)
    const config = promptAssistConfig(sidepanelFormSource)
    expect(config).toContain("form={form}")
    expect(config).toContain("messageRevision={messageRevision}")
    expect(config).toContain("promptAssistMutation={promptAssistMutation}")
    expect(config).toContain(
      "promptAssistSavedAttemptId={promptAssistSavedAttemptId}"
    )
    expect(config).toContain("selected_model: selectedModel")
    expect(config).toMatch(
      /provider_hint:\s*currentChatApiProvider \?\? undefined/
    )
    expect(config).toContain("promptAssistBackendKey={promptAssistBackendKey}")
    expect(config).toMatch(
      /promptAssistAuthorizationRevision=\{\s*promptAssistAuthorizationRevision\s*\}/
    )
    expect(config).toMatch(
      /promptAssistContextKey=\{serverChatId[\s\S]*historyId[\s\S]*"local:sidepanel-draft"\}/
    )
    expect(config).toContain("sending={isSending || streaming}")
    expect(config).toMatch(/\bsurfaceOpen\s+narrow\s/)
    expect(config).toContain("onReturnFocus={promptAssistReturnFocus}")
  })

  it("completes only the exact current submit attempt", () => {
    expect(playgroundSubmitSource).toMatch(
      /let promptAssistAttemptId!:\s*number[\s\S]*beforeSend:\s*\(\)\s*=>\s*\{\s*promptAssistAttemptId = beginPromptAssistReset\(\)[\s\S]*afterSend:\s*\(result\)[\s\S]*isChatSubmitSuccess[\s\S]*markPromptAssistAttemptSaved\(promptAssistAttemptId, result !== undefined\)/,
    );
    expect(sidepanelFormSource).toMatch(
      /promptAssistAttemptId = beginPromptAssistReset\(\)[\s\S]*afterSend: \(result\)[\s\S]*isChatSubmitSuccess[\s\S]*markPromptAssistAttemptSaved\(promptAssistAttemptId, result !== undefined\)/
    )
    expect(playgroundFormSource).not.toContain("markPromptAssistSaved")
    expect(sidepanelFormSource).not.toContain("markPromptAssistSaved")
  })

  it("creates and completes one exact attempt on queue enqueue", () => {
    expect(playgroundFormSource).toMatch(
      /onEnqueueSuccess: \(\) => \{[\s\S]*beginPromptAssistReset\(\)[\s\S]*markPromptAssistAttemptSaved\(attemptId\)/
    )
    expect(queueManagementSource).toMatch(
      /handleEnqueueSuccess[\s\S]*onEnqueueSuccess\?\.\(\)/
    )
    expect(sidepanelFormSource).toMatch(
      /handleQueueEnqueueSuccess[\s\S]*beginPromptAssistReset\(\)[\s\S]*markPromptAssistAttemptSaved\(promptAssistAttemptId\)/
    )
  })

  it("keeps Improve mounted beside Send and hides it while the draft is empty", () => {
    expect(occurrences(toolbarSource, "<PromptAssistComposerAction")).toBe(0)
    expect(occurrences(controlRowSource, "<PromptAssistComposerAction")).toBe(0)
    expect(
      occurrences(playgroundFormSource, "<PromptAssistComposerAction")
    ).toBe(1)
    expect(playgroundFormSource).toContain("improveAction={improveAction}")
    expect(playgroundFormSource).not.toContain("promptAssistAction={promptAssistAction}")
    // Hidden, not unmounted, so the recipe Undo survives an emptied draft.
    expect(playgroundFormSource).toMatch(/const improveAction = \(\s*<span[^>]*hidden=\{!form\.values\.message\.trim\(\)\}/)
    const footer = toolbarSource.indexOf('data-testid="composer-bottom-bar"')
    const action = toolbarSource.indexOf("{improveAction}")
    const send = toolbarSource.indexOf('data-testid="composer-inline-send-control"')
    expect(footer).toBeGreaterThan(-1)
    expect(action).toBeGreaterThan(footer)
    expect(action).toBeLessThan(send)
    expect(playgroundFormSource).toMatch(
      /const sendControl = \(\s*<PlaygroundSendControl[\s\S]*?onSubmitForm=\{handleComposerSend\}/
    )
  })

  it("supplies the same extension action to each mutually exclusive Send cluster", () => {
    expect(
      occurrences(sidepanelFormSource, "<PromptAssistComposerAction")
    ).toBe(1)
    expect(occurrences(controlAreaSource, "{promptAssistAction}")).toBe(1)
    expect(controlAreaSource).toMatch(
      /data-testid="sidepanel-send-action-cluster"[\s\S]*?>\s*\{promptAssistAction\}\s*\{children\}/
    )
    const clusters = [
      ...sidepanelFormSource.matchAll(
        /<SidepanelComposerControlArea([\s\S]*?)<\/SidepanelComposerControlArea>/g
      )
    ]
    expect(clusters).toHaveLength(3)
    for (const [, cluster] of clusters) {
      expect(
        occurrences(cluster, "promptAssistAction={promptAssistAction}")
      ).toBe(1)
      expect(cluster).toContain(
        'type={shouldQueuePrimaryAction ? "button" : "submit"}'
      )
      expect(cluster).toContain("void submitForm()")
    }
    const sharedControls =
      sidepanelFormSource.match(
        /const composerControlAreaNode = \(([\s\S]*?)if \(nextgenComposerEnabled\)/
      )?.[1] ?? ""
    expect(sharedControls).toContain("{isProMode ? (")
    expect(occurrences(sharedControls, "<SidepanelComposerControlArea")).toBe(2)
    const variants = [
      ...sidepanelFormSource.matchAll(
        /<ChatComposer\s+variant="([^"]+)"([\s\S]*?)\/>/g
      )
    ]
    expect(variants.map(([, variant]) => variant)).toEqual(["v5", "v3", "v1"])
    for (const [, variant, props] of variants) {
      if (variant === "v5") {
        expect(props).toContain("sendSlot={v5SendSlot}")
        expect(props).not.toContain("bottomBarSlot=")
      } else {
        expect(props).toContain("bottomBarSlot={composerControlAreaNode}")
        expect(props).not.toContain("sendSlot=")
      }
    }
    expect(sidepanelFormSource).toMatch(
      /const v5SendSlot = \(\s*<SidepanelComposerControlArea[\s\S]*?variant="v5"[\s\S]*?sendSlot=\{v5SendSlot\}/
    )
    expect(sidepanelFormSource).toMatch(
      /return \(\s*(?:<>|<div data-sidepanel-dock-essential[^>]*>)\s*\{composerTextareaShellNode\}\s*\{composerInlineMessagesNode\}\s*(?:\{composerResponseStatusNode\}\s*)?\{composerControlAreaNode\}/
    )
  })

  it("wires the extension sidepanel to the shared composer adapter and does not mislabel the separate quick-chat pop-out", () => {
    expect(sidepanelEntrySource).toContain(
      'export { SidepanelApp as default } from "@/entries/shared/sidepanel-app"'
    )
    expect(sharedSidepanelAppSource).toContain("<SidepanelRouteShell />")
    expect(sidepanelRouteRegistrySource).toMatch(
      /path:\s*"\/chat"[\s\S]*element:\s*<SidepanelChat\s*\/>/
    )
    expect(sidepanelChatSource).toMatch(
      /import\s*\{\s*SidepanelForm,(?:\s*type\s*SidepanelFullPageInfo,)?\s*type\s*SidepanelWebUiOpenSource\s*\}\s*from\s*["']~\/components\/Sidepanel\/Chat\/form["']/,
    );
    expect(
      occurrences(sidepanelFormSource, "<PromptAssistComposerAction")
    ).toBe(1)

    // The product's pop-out entry is a separate Quick Chat surface, not a
    // recipe-capable composer. Contract tests must not relabel it as one.
    expect(quickChatPopoutSource).toContain("<QuickChatInput")
    expect(quickChatPopoutSource).not.toContain("PromptAssistComposerAction")
  })

  it("routes Sidepanel model recovery to settings that contain model selection", () => {
    expect(sidepanelFormSource).toContain(
      "onSelectModel={() => setOpenModelSettings(true)}"
    )
    expect(sidepanelFormSource).toMatch(
      /\{modelSettingsPresent && \([\s\S]*<CurrentChatModelSettings/
    )
    expect(sidepanelFormSource).toContain("afterClose={completeModelSettingsClose}")
    expect(currentChatModelSettingsSource).toContain("<ModelBasicsTab")
    expect(modelBasicsTabSource).toContain('defaultValue: "API / model"')
  })
})
