import React from "react"
import { useTranslation } from "react-i18next"
import { Tooltip } from "antd"
import { Plus, RefreshCw, Upload } from "lucide-react"

import {
  cloneChatMacro,
  getChatMacroSettings,
  listChatMacros,
  setChatMacroEnabled,
  updateChatMacroSettings,
  type ChatMacroSettings,
  type ChatMacroSummary
} from "@/services/chat-macros"
import {
  ChatMacroEditor,
  type ChatMacroEditorImportSource
} from "./ChatMacroEditor"
import { readMacroImport } from "./chat-macro-editor-utils"
import { OutputProfileEditor } from "./OutputProfileEditor"

type ActiveTab = "macros" | "profiles"
type Selection = { kind: "macro"; name: string } | { kind: "new" } | null

const responseError = (status: number, error?: string): string =>
  error || `Request failed (${status})`

const headerButtonClassName =
  "inline-flex h-9 items-center gap-1.5 rounded-md border border-border bg-surface px-3 text-sm font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"

const iconButtonClassName =
  "inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"

const tabClassName = (active: boolean): string =>
  [
    "inline-flex h-9 items-center border-b-2 px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
    active
      ? "border-primary text-primary"
      : "border-transparent text-text-muted hover:border-border hover:text-text"
  ].join(" ")

const selectionKey = (macro: ChatMacroSummary): string => `${macro.source}:${macro.name}`

const catalogValidation = (macro: ChatMacroSummary): {
  label: "Valid" | "Invalid" | "Unknown"
  className: string
} => {
  if (macro.validation_status === "valid") {
    return { label: "Valid", className: "text-success" }
  }
  if (macro.validation_status === "invalid") {
    return { label: "Invalid", className: "text-danger" }
  }
  return { label: "Unknown", className: "text-text-muted" }
}

export const ChatMacrosSettings = () => {
  const { t } = useTranslation("settings")
  const label = (key: string, defaultValue: string) => t(`chatMacrosSettings.${key}`, defaultValue)
  const [activeTab, setActiveTab] = React.useState<ActiveTab>("macros")
  const [macros, setMacros] = React.useState<ChatMacroSummary[]>([])
  const [catalogLoading, setCatalogLoading] = React.useState(true)
  const [catalogError, setCatalogError] = React.useState<string | null>(null)
  const [settings, setSettings] = React.useState<ChatMacroSettings | null>(null)
  const [settingsLoading, setSettingsLoading] = React.useState(true)
  const [settingsError, setSettingsError] = React.useState<string | null>(null)
  const [selection, setSelection] = React.useState<Selection>(null)
  const [busyMacro, setBusyMacro] = React.useState<string | null>(null)
  const [cloneSource, setCloneSource] = React.useState<ChatMacroSummary | null>(null)
  const [cloneName, setCloneName] = React.useState("")
  const [cloneError, setCloneError] = React.useState<string | null>(null)
  const [cloneBusy, setCloneBusy] = React.useState(false)
  const [importSource, setImportSource] = React.useState<ChatMacroEditorImportSource | null>(null)
  const [importError, setImportError] = React.useState<string | null>(null)
  const [retentionBusy, setRetentionBusy] = React.useState(false)
  const importInputRef = React.useRef<HTMLInputElement>(null)
  const importRequestRef = React.useRef(0)
  const mountedRef = React.useRef(false)
  const catalogRequestRef = React.useRef(0)
  const settingsRequestRef = React.useRef(0)
  const selectionGeneration = React.useRef(0)

  const refreshCatalog = React.useCallback(async (preferredName?: string) => {
    if (!mountedRef.current) return
    const generation = selectionGeneration.current
    const request = ++catalogRequestRef.current
    setCatalogLoading(true)
    setCatalogError(null)

    try {
      const response = await listChatMacros()
      if (!mountedRef.current || request !== catalogRequestRef.current) return

      if (!response.ok || !response.data) {
        setCatalogError(responseError(response.status, response.error))
        return
      }

      const nextMacros = response.data.macros
      setMacros(nextMacros)
      setSelection((current) => {
        if (generation === selectionGeneration.current && preferredName && nextMacros.some((macro) => macro.name === preferredName)) {
          return { kind: "macro", name: preferredName }
        }
        if (current?.kind === "new") return current
        if (current?.kind === "macro" && nextMacros.some((macro) => macro.name === current.name)) {
          return current
        }
        return nextMacros[0] ? { kind: "macro", name: nextMacros[0].name } : { kind: "new" }
      })
    } catch (error) {
      if (mountedRef.current && request === catalogRequestRef.current) {
        setCatalogError(error instanceof Error ? error.message : "Unable to load macro catalog.")
      }
    } finally {
      if (mountedRef.current && request === catalogRequestRef.current) {
        setCatalogLoading(false)
      }
    }
  }, [])

  const refreshSettings = React.useCallback(async () => {
    const request = ++settingsRequestRef.current
    setSettingsLoading(true)
    setSettingsError(null)

    try {
      const response = await getChatMacroSettings()
      if (!mountedRef.current || request !== settingsRequestRef.current) return

      if (!response.ok || !response.data?.settings) {
        setSettingsError(responseError(response.status, response.error))
        return
      }

      setSettings(response.data.settings)
    } catch (error) {
      if (mountedRef.current && request === settingsRequestRef.current) {
        setSettingsError(error instanceof Error ? error.message : "Unable to load macro settings.")
      }
    } finally {
      if (mountedRef.current && request === settingsRequestRef.current) {
        setSettingsLoading(false)
      }
    }
  }, [])

  React.useEffect(() => {
    mountedRef.current = true
    void refreshCatalog()
    void refreshSettings()

    return () => {
      mountedRef.current = false
      catalogRequestRef.current += 1
      settingsRequestRef.current += 1
    }
  }, [refreshCatalog, refreshSettings])

  const selectedMacro = selection?.kind === "macro"
    ? macros.find((macro) => macro.name === selection.name) || null
    : null
  const outputProfileNames = settings
    ? Object.keys(settings.output_profiles)
    : ["default"]

  const selectMacro = React.useCallback((macro: ChatMacroSummary) => {
    selectionGeneration.current += 1
    setCloneSource(null)
    setCloneName("")
    setCloneError(null)
    setSelection({ kind: "macro", name: macro.name })
  }, [])

  const openNewMacro = React.useCallback(() => {
    selectionGeneration.current += 1
    setCloneSource(null)
    setCloneName("")
    setCloneError(null)
    setImportError(null)
    setSelection({ kind: "new" })
  }, [])

  const importMacro = React.useCallback(() => {
    setImportError(null)
    importInputRef.current?.click()
  }, [])

  const handleImportFile = React.useCallback(async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ""
    if (!file) return

    const generation = ++selectionGeneration.current
    try {
      const raw = await readMacroImport(file)
      if (!mountedRef.current || generation !== selectionGeneration.current) return
      openNewMacro()
      setImportSource({ requestId: ++importRequestRef.current, raw })
    } catch (error) {
      if (mountedRef.current && generation === selectionGeneration.current) {
        setImportError(error instanceof Error ? error.message : "Unable to import macro YAML.")
      }
    }
  }, [openNewMacro])

  const toggleMacro = React.useCallback(async (macro: ChatMacroSummary) => {
    setBusyMacro(macro.name)
    setCatalogError(null)

    try {
      const response = await setChatMacroEnabled(macro.name, !macro.enabled)
      if (!mountedRef.current) return
      if (!response.ok) {
        setCatalogError(responseError(response.status, response.error))
        return
      }
      await refreshCatalog()
    } catch (error) {
      if (mountedRef.current) {
        setCatalogError(error instanceof Error ? error.message : "Unable to update macro state.")
      }
    } finally {
      if (mountedRef.current) setBusyMacro(null)
    }
  }, [refreshCatalog])

  const requestClone = React.useCallback((macro: ChatMacroSummary) => {
    setCloneSource(macro)
    setCloneName("")
    setCloneError(null)
  }, [])

  const cloneMacro = React.useCallback(async () => {
    if (!cloneSource) return
    const name = cloneName.trim()
    if (!name) {
      setCloneError("Clone macro name is required.")
      return
    }

    setCloneBusy(true)
    setCloneError(null)
    const generation = selectionGeneration.current
    try {
      const response = await cloneChatMacro(cloneSource.name, { name, command: name })
      if (!mountedRef.current) return
      if (generation !== selectionGeneration.current) {
        if (response.ok) await refreshCatalog()
        return
      }
      if (!response.ok) {
        setCloneError(responseError(response.status, response.error))
        return
      }
      setCloneSource(null)
      setCloneName("")
      await refreshCatalog(name)
    } catch (error) {
      if (mountedRef.current && generation === selectionGeneration.current) {
        setCloneError(error instanceof Error ? error.message : "Unable to clone macro.")
      }
    } finally {
      if (mountedRef.current) setCloneBusy(false)
    }
  }, [cloneName, cloneSource, refreshCatalog])

  // Mutation callbacks belong to the selection that rendered the editor.
  const editorGeneration = selectionGeneration.current
  const handleSaved = React.useCallback((name: string) => {
    if (!mountedRef.current) return
    if (editorGeneration !== selectionGeneration.current) {
      void refreshCatalog()
      return
    }
    selectionGeneration.current += 1
    setCloneSource(null)
    setCloneName("")
    setSelection({ kind: "macro", name })
    void refreshCatalog(name)
  }, [editorGeneration, refreshCatalog])

  const handleDeleted = React.useCallback(() => {
    if (!mountedRef.current) return
    if (editorGeneration !== selectionGeneration.current) {
      void refreshCatalog()
      return
    }
    selectionGeneration.current += 1
    setCloneSource(null)
    setCloneName("")
    setSelection(null)
    void refreshCatalog()
  }, [editorGeneration, refreshCatalog])

  const handleCatalogChanged = React.useCallback(() => {
    void refreshCatalog()
  }, [refreshCatalog])

  const handleSettingsSaved = React.useCallback((nextSettings: ChatMacroSettings) => {
    if (mountedRef.current) setSettings(nextSettings)
  }, [])

  const toggleRetainScratchBranches = React.useCallback(async () => {
    if (!settings || retentionBusy) return
    const nextValue = !Boolean(settings.retain_scratch_branches)
    setRetentionBusy(true)
    setSettingsError(null)
    try {
      const response = await updateChatMacroSettings({
        ...settings,
        retain_scratch_branches: nextValue
      })
      if (!mountedRef.current) return
      if (!response.ok || !response.data?.settings) {
        setSettingsError(responseError(response.status, response.error))
        return
      }
      setSettings(response.data.settings)
    } catch (error) {
      if (mountedRef.current) {
        setSettingsError(
          error instanceof Error ? error.message : "Unable to update macro retention setting."
        )
      }
    } finally {
      if (mountedRef.current) setRetentionBusy(false)
    }
  }, [retentionBusy, settings])

  const handleImportConsumed = React.useCallback((requestId: number) => {
    setImportSource((current) => current?.requestId === requestId ? null : current)
  }, [])

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-5 px-4 py-4 text-text">
      <header className="flex flex-col gap-3 border-b border-border pb-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-semibold">{label("title", "Chat macros")}</h1>
          <p className="mt-1 max-w-3xl text-sm text-text-muted">
            {label("description", "Author reusable chat workflows and shape how their results are returned.")}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2" data-testid="chat-macro-header-actions">
          <input
            ref={importInputRef}
            type="file"
            className="sr-only"
            accept=".yaml,.yml,text/yaml,text/plain"
            aria-label={label("importFile", "Import macro YAML file")}
            onChange={(event) => void handleImportFile(event)}
          />
          <button type="button" className={headerButtonClassName} onClick={openNewMacro}>
            <Plus aria-hidden="true" size={16} />
            {label("new", "New macro")}
          </button>
          <button
            type="button"
            aria-label={label("importLabel", "Import macro")}
            className={headerButtonClassName}
            onClick={importMacro}
          >
            <Upload aria-hidden="true" size={16} />
            {label("import", "Import")}
          </button>
          <Tooltip title={label("refresh", "Refresh macros")}>
            <button
              type="button"
              aria-label={label("refresh", "Refresh macros")}
              className={iconButtonClassName}
              onClick={() => {
                void refreshCatalog()
                void refreshSettings()
              }}
            >
              <RefreshCw aria-hidden="true" size={16} />
            </button>
          </Tooltip>
        </div>
      </header>

      {importError ? <p className="text-sm font-medium text-danger" role="alert">{importError}</p> : null}

      <div className="flex border-b border-border" role="tablist" aria-label={label("tabs", "Chat macro settings views")}>
        <button
          id="chat-macros-tab"
          type="button"
          role="tab"
          aria-selected={activeTab === "macros"}
          aria-controls="chat-macros-panel"
          className={tabClassName(activeTab === "macros")}
          onClick={() => setActiveTab("macros")}
        >
          {label("macros", "Macros")}
        </button>
        <button
          id="chat-macro-profiles-tab"
          type="button"
          role="tab"
          aria-selected={activeTab === "profiles"}
          aria-controls="chat-macro-profiles-panel"
          className={tabClassName(activeTab === "profiles")}
          onClick={() => setActiveTab("profiles")}
        >
          {label("profiles", "Output profiles")}
        </button>
      </div>

      <div
        id="chat-macros-panel"
        role="tabpanel"
        aria-labelledby="chat-macros-tab"
        hidden={activeTab !== "macros"}
      >
        <div className="mb-4 flex items-center justify-between gap-3 rounded-md border border-border bg-surface px-3 py-2">
          <div className="min-w-0">
            <span className="block text-sm font-medium text-text">
              {label("retainScratchBranches", "Retain ACP scratch branches by default (temporary when off)")}
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={Boolean(settings?.retain_scratch_branches)}
            aria-label={label("retainScratchBranches", "Retain ACP scratch branches by default (temporary when off)")}
            disabled={settingsLoading || !settings || retentionBusy}
            onClick={() => void toggleRetainScratchBranches()}
            className={[
              "inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50",
              settings?.retain_scratch_branches ? "border-primary bg-primary" : "border-border bg-surface"
            ].join(" ")}
          >
            <span
              className={[
                "block h-4 w-4 rounded-full bg-white transition-transform",
                settings?.retain_scratch_branches ? "translate-x-5" : "translate-x-1"
              ].join(" ")}
            />
          </button>
        </div>
        <div className="grid min-w-0 gap-5 xl:grid-cols-[minmax(220px,300px)_minmax(0,1fr)]">
          <aside className="min-w-0 border-b border-border pb-4 xl:border-b-0 xl:border-r xl:pb-0 xl:pr-4" aria-label={label("catalog", "Macro catalog")}>
            <div className="mb-2 flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold">{label("macros", "Macros")}</h2>
              {catalogLoading ? <span className="text-xs text-text-muted">{label("loadingMacros", "Loading macros")}</span> : null}
            </div>

            {catalogError ? (
              <div className="mb-3 flex flex-wrap items-center gap-2 rounded-md border border-danger/40 bg-danger/10 px-3 py-2" role="alert">
                <span className="min-w-0 flex-1 text-sm font-medium text-danger">{catalogError}</span>
                <button
                  type="button"
                  className="text-sm font-medium text-danger underline decoration-danger/50 underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  onClick={() => void refreshCatalog()}
                >
                  {label("retryCatalog", "Retry macro list")}
                </button>
              </div>
            ) : null}

            <div className="divide-y divide-border border-y border-border">
              {macros.map((macro) => {
                const selected = selectedMacro?.name === macro.name
                const validation = catalogValidation(macro)
                return (
                  <div
                    key={selectionKey(macro)}
                    className={[
                      "grid min-w-0 grid-cols-[minmax(0,1fr)_auto] gap-2 px-2 py-2",
                      selected ? "bg-surface2/70" : "bg-transparent"
                    ].join(" ")}
                  >
                    <button
                      type="button"
                      aria-label={t("chatMacrosSettings.select", { command: macro.command, defaultValue: `Select /${macro.command}` })}
                      aria-pressed={selected}
                      className="min-w-0 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      onClick={() => selectMacro(macro)}
                    >
                      <span className="block truncate text-sm font-medium text-text">/{macro.command}</span>
                      <span className="mt-1 flex flex-wrap gap-x-2 gap-y-1 text-xs text-text-muted">
                        <span>{label(macro.source, macro.source)}</span>
                        <span>{macro.enabled ? label("enabled", "Enabled") : label("disabled", "Disabled")}</span>
                        <span className={validation.className} title={macro.validation_error || undefined}>
                          {label(validation.label.toLowerCase(), validation.label)}
                        </span>
                      </span>
                    </button>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={macro.enabled}
                      aria-label={t("chatMacrosSettings.toggle", { command: macro.command, defaultValue: `Toggle /${macro.command}` })}
                      disabled={busyMacro === macro.name}
                      onClick={() => void toggleMacro(macro)}
                      className={[
                        "mt-1 inline-flex h-6 w-11 items-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50",
                        macro.enabled ? "border-primary bg-primary" : "border-border bg-surface"
                      ].join(" ")}
                    >
                      <span
                        className={[
                          "block h-4 w-4 rounded-full bg-white transition-transform",
                          macro.enabled ? "translate-x-5" : "translate-x-1"
                        ].join(" ")}
                      />
                    </button>
                  </div>
                )
              })}
              {!catalogLoading && macros.length === 0 ? (
                <p className="px-2 py-3 text-sm text-text-muted">{label("empty", "No macros found.")}</p>
              ) : null}
            </div>
          </aside>

          <div className="min-w-0">
            {cloneSource ? (
              <section className="mb-4 border-y border-border py-3" aria-labelledby="chat-macro-clone-title">
                <h2 id="chat-macro-clone-title" className="mb-3 text-sm font-semibold text-text">
                  {t("chatMacrosSettings.clone", { command: cloneSource.command, defaultValue: `Clone /${cloneSource.command}` })}
                </h2>
                <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
                  <label className="min-w-0 flex-1 text-sm font-medium text-text" htmlFor="chat-macro-clone-name">
                    {label("cloneName", "Clone macro name")}
                    <input
                      id="chat-macro-clone-name"
                      className="mt-1 h-9 w-full rounded-md border border-border bg-surface px-2.5 text-sm text-text outline-none focus:border-primary focus:ring-2 focus:ring-focus disabled:cursor-not-allowed disabled:opacity-60"
                      value={cloneName}
                      disabled={cloneBusy}
                      onChange={(event) => {
                        setCloneName(event.target.value)
                        setCloneError(null)
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    className="inline-flex h-9 items-center justify-center rounded-md bg-primary px-3 text-sm font-medium text-white transition-colors hover:bg-primaryStrong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                    disabled={cloneBusy || !cloneName.trim()}
                    onClick={() => void cloneMacro()}
                  >
                    {cloneBusy ? label("cloning", "Cloning") : t("chatMacrosSettings.clone", { command: cloneSource.command, defaultValue: `Clone /${cloneSource.command}` })}
                  </button>
                </div>
                {cloneError ? <p className="mt-2 text-sm font-medium text-danger" role="alert">{cloneError}</p> : null}
              </section>
            ) : null}

            <ChatMacroEditor
              selected={selectedMacro}
              outputProfileNames={outputProfileNames}
              onSaved={handleSaved}
              onDeleted={handleDeleted}
              onCatalogChanged={handleCatalogChanged}
              onCloneRequested={requestClone}
              onImportConsumed={handleImportConsumed}
              importSource={importSource}
            />
          </div>
        </div>
      </div>

      <section
        id="chat-macro-profiles-panel"
        role="tabpanel"
        aria-labelledby="chat-macro-profiles-tab"
        hidden={activeTab !== "profiles"}
      >
          {settingsLoading ? <p className="text-sm text-text-muted">{label("loadingProfiles", "Loading output profiles")}</p> : null}
          {!settingsLoading && settingsError ? (
            <div className="flex flex-wrap items-center gap-3 rounded-md border border-danger/40 bg-danger/10 px-3 py-2" role="alert">
              <span className="min-w-0 flex-1 text-sm font-medium text-danger">{settingsError}</span>
              <button
                type="button"
                className="text-sm font-medium text-danger underline decoration-danger/50 underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                onClick={() => void refreshSettings()}
              >
                {label("retrySettings", "Retry settings")}
              </button>
            </div>
          ) : null}
          {settings ? (
            <OutputProfileEditor settings={settings} onSaved={handleSettingsSaved} />
          ) : null}
      </section>
    </div>
  )
}

export default ChatMacrosSettings
