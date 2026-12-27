import React, { Suspense } from "react"
import { Button, Input, Modal, Select } from "antd"
import { ExternalLink } from "lucide-react"
import type { TFunction } from "i18next"
import type {
  StarterListApplyResponse,
  WatchlistContainer,
  WatchlistDomain,
  WatchlistPriority,
  WatchlistStatus
} from "@/types/watchlists"
import {
  WatchlistSetupWizard,
  type WatchlistSetupPreset
} from "./SetupWizard"
import {
  WATCHLISTS_ISSUE_REPORT_URL,
  WATCHLISTS_MAIN_DOCS_URL
} from "./shared/help-docs"
import { WatchlistsCommandPalette } from "./shared/WatchlistsCommandPalette"
import {
  WATCHLIST_DOMAIN_LABELS,
  WATCHLIST_PRIORITY_LABELS,
  WATCHLIST_STATUS_LABELS
} from "./WatchlistsHeader"

const WatchlistsDiscoveryChatDrawer = React.lazy(() =>
  import("./DiscoveryChat/WatchlistsDiscoveryChatDrawer").then((module) => ({
    default: module.WatchlistsDiscoveryChatDrawer
  }))
)
const StarterListsModal = React.lazy(() =>
  import("./StarterLists/StarterListsModal").then((module) => ({
    default: module.StarterListsModal
  }))
)

export type WatchlistsTabKey =
  | "overview"
  | "sources"
  | "jobs"
  | "runs"
  | "items"
  | "alerts"
  | "outputs"
  | "templates"
  | "settings"

export interface OrientationAction {
  key: string
  label: string
  target: WatchlistsTabKey
}

export interface TabOrientation {
  title: string
  description: string
  actions: OrientationAction[]
}

export interface WatchlistFormState {
  name: string
  description: string
  objective: string
  domain: WatchlistDomain
  status: WatchlistStatus
  priority: WatchlistPriority
  tagsText: string
}

export interface SetupWizardLaunchConfig {
  preset?: WatchlistSetupPreset
  includeAudio?: boolean
  importOpml?: boolean
}

type SetupWizardProps = React.ComponentProps<typeof WatchlistSetupWizard>
type CommandPaletteProps = React.ComponentProps<typeof WatchlistsCommandPalette>

export interface WatchlistsModalsHostProps {
  t: TFunction
  isConstrained: boolean
  showAllViews: boolean
  selectedWatchlist: WatchlistContainer | null
  selectedWatchlistId: number | null
  showingAll: boolean
  switcherWatchlists: WatchlistContainer[]
  setupWizardOpen: boolean
  setupWizardConfig: SetupWizardLaunchConfig
  onCancelSetupWizard: () => void
  onCreateWatchlist: SetupWizardProps["onCreateWatchlist"]
  onCreateSetupSources: SetupWizardProps["onCreateSources"]
  onUpdateSetupSource: SetupWizardProps["onUpdateSource"]
  onCreateSetupJob: SetupWizardProps["onCreateJob"]
  onUpdateSetupJob: SetupWizardProps["onUpdateJob"]
  onCompleteSetupWizard: SetupWizardProps["onComplete"]
  watchlistFormOpen: boolean
  watchlistFormSaving: boolean
  watchlistForm: WatchlistFormState
  watchlistFormNameError?: string | null
  onWatchlistFormChange: React.Dispatch<React.SetStateAction<WatchlistFormState>>
  onCloseWatchlistForm: () => void
  onSaveWatchlistForm: () => void
  onOpenDeleteConfirm: () => void
  deleteConfirmOpen: boolean
  deleting: boolean
  onConfirmDeleteWatchlist: () => void
  onCancelDeleteConfirm: () => void
  commandPaletteOpen: boolean
  onCloseCommandPalette: () => void
  commandPaletteCommands: CommandPaletteProps["commands"]
  hasOpenedDiscoveryChat: boolean
  discoveryChatOpen: boolean
  onCloseDiscoveryChat: () => void
  hasOpenedStarterLists: boolean
  starterListsOpen: boolean
  onCloseStarterLists: () => void
  activeStarterWatchlist: Pick<WatchlistContainer, "id" | "name"> | null
  onOpenDiscoveryChat: () => void
  onStarterListApplied: (response: StarterListApplyResponse) => void
  shortcutsHelpOpen: boolean
  onCloseShortcutsHelp: () => void
  onHelpAfterOpenChange: (open: boolean) => void
  activeTabHelpHref: string
  activeTabHelpLabel: string
  activeTabOrientation: TabOrientation
  onNavigateFromHelp: (target: WatchlistsTabKey) => void
  onStartTour?: () => void
}

export const WatchlistsModalsHost: React.FC<WatchlistsModalsHostProps> = ({
  t,
  isConstrained,
  showAllViews,
  selectedWatchlist,
  selectedWatchlistId,
  showingAll,
  switcherWatchlists,
  setupWizardOpen,
  setupWizardConfig,
  onCancelSetupWizard,
  onCreateWatchlist,
  onCreateSetupSources,
  onUpdateSetupSource,
  onCreateSetupJob,
  onUpdateSetupJob,
  onCompleteSetupWizard,
  watchlistFormOpen,
  watchlistFormSaving,
  watchlistForm,
  watchlistFormNameError,
  onWatchlistFormChange,
  onCloseWatchlistForm,
  onSaveWatchlistForm,
  onOpenDeleteConfirm,
  deleteConfirmOpen,
  deleting,
  onConfirmDeleteWatchlist,
  onCancelDeleteConfirm,
  commandPaletteOpen,
  onCloseCommandPalette,
  commandPaletteCommands,
  hasOpenedDiscoveryChat,
  discoveryChatOpen,
  onCloseDiscoveryChat,
  hasOpenedStarterLists,
  starterListsOpen,
  onCloseStarterLists,
  activeStarterWatchlist,
  onOpenDiscoveryChat,
  onStarterListApplied,
  shortcutsHelpOpen,
  onCloseShortcutsHelp,
  onHelpAfterOpenChange,
  activeTabHelpHref,
  activeTabHelpLabel,
  activeTabOrientation,
  onNavigateFromHelp,
  onStartTour
}) => (
  <>
    <WatchlistSetupWizard
      open={setupWizardOpen}
      initialPreset={setupWizardConfig.preset}
      initialIncludeAudio={setupWizardConfig.includeAudio}
      initialImportOpml={setupWizardConfig.importOpml}
      onCancel={onCancelSetupWizard}
      onCreateWatchlist={onCreateWatchlist}
      onCreateSources={onCreateSetupSources}
      onUpdateSource={onUpdateSetupSource}
      onCreateJob={onCreateSetupJob}
      onUpdateJob={onUpdateSetupJob}
      onComplete={onCompleteSetupWizard}
    />

    <Modal
      rootClassName="watchlists-portal"
      open={watchlistFormOpen}
      onCancel={onCloseWatchlistForm}
      onOk={onSaveWatchlistForm}
      title={t("watchlists:containers.editTitle", "Edit Watchlist")}
      okText={t("common:save", "Save")}
      cancelText={t("common:cancel", "Cancel")}
      confirmLoading={watchlistFormSaving}
      destroyOnHidden
    >
      <div className="space-y-4">
        <div>
          <label htmlFor="watchlist-container-name" className="mb-1 block text-sm font-medium text-text">
            {t("watchlists:containers.nameLabel", "Name")}
          </label>
          <Input
            id="watchlist-container-name"
            aria-label={t("watchlists:containers.nameLabel", "Name")}
            aria-invalid={Boolean(watchlistFormNameError)}
            aria-describedby={watchlistFormNameError ? "watchlist-container-name-error" : undefined}
            status={watchlistFormNameError ? "error" : undefined}
            value={watchlistForm.name}
            onChange={(event) =>
              onWatchlistFormChange((previous) => ({
                ...previous,
                name: event.target.value
              }))
            }
            placeholder={t("watchlists:containers.namePlaceholder", "Healthcare ransomware")}
          />
          {watchlistFormNameError && (
            <p
              id="watchlist-container-name-error"
              role="alert"
              className="mt-1 mb-0 text-xs text-danger"
              data-testid="watchlist-container-name-error"
            >
              {watchlistFormNameError}
            </p>
          )}
        </div>
        <div>
          <label htmlFor="watchlist-container-objective" className="mb-1 block text-sm font-medium text-text">
            {t("watchlists:containers.objectiveLabel", "Objective")}
          </label>
          <Input.TextArea
            id="watchlist-container-objective"
            aria-label={t("watchlists:containers.objectiveLabel", "Objective")}
            value={watchlistForm.objective}
            rows={3}
            onChange={(event) =>
              onWatchlistFormChange((previous) => ({
                ...previous,
                objective: event.target.value
              }))
            }
            placeholder={t(
              "watchlists:containers.objectivePlaceholder",
              "Track new updates and alert-worthy changes for this investigation."
            )}
          />
        </div>
        <div>
          <label htmlFor="watchlist-container-description" className="mb-1 block text-sm font-medium text-text">
            {t("watchlists:containers.descriptionLabel", "Description")}
          </label>
          <Input.TextArea
            id="watchlist-container-description"
            aria-label={t("watchlists:containers.descriptionLabel", "Description")}
            value={watchlistForm.description}
            rows={2}
            onChange={(event) =>
              onWatchlistFormChange((previous) => ({
                ...previous,
                description: event.target.value
              }))
            }
          />
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label htmlFor="watchlist-container-domain" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.domainLabel", "Domain")}
            </label>
            <Select
              id="watchlist-container-domain"
              aria-label={t("watchlists:containers.domainLabel", "Domain")}
              className="w-full"
              value={watchlistForm.domain}
              onChange={(domain) =>
                onWatchlistFormChange((previous) => ({
                  ...previous,
                  domain: domain as WatchlistDomain
                }))
              }
              options={[
                { value: "general", label: WATCHLIST_DOMAIN_LABELS.general },
                { value: "cti_osint", label: WATCHLIST_DOMAIN_LABELS.cti_osint },
                { value: "news", label: WATCHLIST_DOMAIN_LABELS.news },
                { value: "sports", label: WATCHLIST_DOMAIN_LABELS.sports },
                { value: "culture", label: WATCHLIST_DOMAIN_LABELS.culture },
                { value: "creator", label: WATCHLIST_DOMAIN_LABELS.creator }
              ]}
            />
          </div>
          <div>
            <label htmlFor="watchlist-container-priority" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.priorityLabel", "Priority")}
            </label>
            <Select
              id="watchlist-container-priority"
              aria-label={t("watchlists:containers.priorityLabel", "Priority")}
              className="w-full"
              value={watchlistForm.priority}
              onChange={(priority) =>
                onWatchlistFormChange((previous) => ({
                  ...previous,
                  priority: priority as WatchlistPriority
                }))
              }
              options={[
                { value: "low", label: WATCHLIST_PRIORITY_LABELS.low },
                { value: "medium", label: WATCHLIST_PRIORITY_LABELS.medium },
                { value: "high", label: WATCHLIST_PRIORITY_LABELS.high },
                { value: "critical", label: WATCHLIST_PRIORITY_LABELS.critical }
              ]}
            />
          </div>
          <div>
            <label htmlFor="watchlist-container-status" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.statusLabel", "Status")}
            </label>
            <Select
              id="watchlist-container-status"
              aria-label={t("watchlists:containers.statusLabel", "Status")}
              className="w-full"
              value={watchlistForm.status}
              onChange={(status) =>
                onWatchlistFormChange((previous) => ({
                  ...previous,
                  status: status as WatchlistStatus
                }))
              }
              options={[
                { value: "active", label: WATCHLIST_STATUS_LABELS.active },
                { value: "paused", label: WATCHLIST_STATUS_LABELS.paused },
                { value: "archived", label: WATCHLIST_STATUS_LABELS.archived }
              ]}
            />
          </div>
        </div>
        <div>
          <label htmlFor="watchlist-container-tags" className="mb-1 block text-sm font-medium text-text">
            {t("watchlists:containers.tagsLabel", "Tags")}
          </label>
          <Input
            id="watchlist-container-tags"
            aria-label={t("watchlists:containers.tagsLabel", "Tags")}
            value={watchlistForm.tagsText}
            onChange={(event) =>
              onWatchlistFormChange((previous) => ({
                ...previous,
                tagsText: event.target.value
              }))
            }
            placeholder={t("watchlists:containers.tagsPlaceholder", "ransomware, hospitals")}
          />
        </div>
        {selectedWatchlist && (
          <div className="border-t border-border pt-4">
            <Button
              danger
              onClick={onOpenDeleteConfirm}
              data-testid="watchlists-delete-container"
            >
              {t("watchlists:containers.delete", "Delete Watchlist")}
            </Button>
          </div>
        )}
      </div>
    </Modal>

    <Modal
      rootClassName="watchlists-portal"
      open={deleteConfirmOpen}
      title={t("watchlists:containers.deleteTitle", "Delete {{name}}?", {
        name: selectedWatchlist?.name ?? ""
      })}
      okText={t("watchlists:containers.delete", "Delete Watchlist")}
      okButtonProps={{ danger: true }}
      cancelText={t("common:cancel", "Cancel")}
      confirmLoading={deleting}
      onOk={onConfirmDeleteWatchlist}
      onCancel={onCancelDeleteConfirm}
      destroyOnHidden
    >
      <p>
        {t(
          "watchlists:containers.deleteBody",
          "Its monitors stop running and it leaves this list. Feeds, updates and reports are kept, and you can undo right after deleting."
        )}
      </p>
    </Modal>

    <WatchlistsCommandPalette
      open={commandPaletteOpen}
      onClose={onCloseCommandPalette}
      commands={commandPaletteCommands}
    />

    {(hasOpenedDiscoveryChat || discoveryChatOpen) && (
      <Suspense fallback={null}>
        <WatchlistsDiscoveryChatDrawer
          open={discoveryChatOpen}
          onClose={onCloseDiscoveryChat}
          selectedWatchlistId={showingAll ? null : selectedWatchlistId}
          watchlists={switcherWatchlists}
        />
      </Suspense>
    )}

    {(hasOpenedStarterLists || starterListsOpen) && (
      <Suspense fallback={null}>
        <StarterListsModal
          open={starterListsOpen}
          onClose={onCloseStarterLists}
          activeWatchlist={activeStarterWatchlist}
          onOpenDiscoveryChat={onOpenDiscoveryChat}
          onApplied={onStarterListApplied}
        />
      </Suspense>
    )}

    <Modal
      rootClassName="watchlists-portal"
      open={shortcutsHelpOpen}
      onCancel={onCloseShortcutsHelp}
      afterOpenChange={onHelpAfterOpenChange}
      title={t("watchlists:accessibilityHardening.help.title", "Watchlists help")}
      footer={null}
      width={isConstrained ? "100%" : 520}
      className={isConstrained ? "max-w-full" : undefined}
      data-testid="watchlists-shortcuts-help"
    >
      <div
        className="min-w-0 max-w-full space-y-5 overflow-x-hidden break-words text-sm text-start"
        data-testid="watchlists-help-panel"
      >
        <div className="flex min-w-0 flex-wrap gap-3">
          <a
            href={WATCHLISTS_MAIN_DOCS_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
            data-testid="watchlists-main-docs-link"
          >
            {t("watchlists:help.docs", "Watchlists docs")}
            <ExternalLink className="h-3.5 w-3.5" aria-hidden />
          </a>
          <a
            href={activeTabHelpHref}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
            data-testid="watchlists-context-docs-link"
          >
            {t("watchlists:help.learnMoreTab", "Learn more: {{tab}}", { tab: activeTabHelpLabel })}
            <ExternalLink className="h-3.5 w-3.5" aria-hidden />
          </a>
          <a
            href={WATCHLISTS_ISSUE_REPORT_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
          >
            {t("watchlists:help.reportIssue", "Report an issue")}
            <ExternalLink className="h-3.5 w-3.5" aria-hidden />
          </a>
        </div>

        <div className="rounded-lg border border-border p-3" data-testid="watchlists-orientation-help">
          <div className="font-medium text-text" data-testid="watchlists-orientation-title">
            {activeTabOrientation.title}
          </div>
          <p
            className="mt-1 break-words text-text-muted [overflow-wrap:anywhere]"
            data-testid="watchlists-orientation-description"
          >
            {activeTabOrientation.description}
          </p>
          <div className="mt-2 flex flex-wrap gap-2">
            {activeTabOrientation.actions.map((action) => (
              <Button
                key={action.key}
                className="min-h-11"
                data-testid={`watchlists-orientation-action-${action.key}`}
                onClick={() => onNavigateFromHelp(action.target)}
              >
                {action.label}
              </Button>
            ))}
            {onStartTour && (
              <Button
                className="min-h-11"
                data-testid="watchlists-help-start-tour"
                onClick={onStartTour}
              >
                {t("watchlists:help.startTour", "Start guided tour")}
              </Button>
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="font-medium text-text">
            {t("watchlists:keyboardShortcuts.title", "Keyboard shortcuts")}
          </div>
          {[
            { keys: ".", label: t("watchlists:keyboardShortcuts.commandPalette", "Command palette") },
            {
              keys: showAllViews ? "1 \u2013 9" : "1 \u2013 5",
              label: t("watchlists:keyboardShortcuts.switchTab", "Switch tab")
            },
            {
              keys: "N",
              label: t("watchlists:keyboardShortcuts.newEntity", "Add a feed (or a monitor, in Monitors)")
            },
            { keys: "R", label: t("watchlists:keyboardShortcuts.refresh", "Refresh") },
            { keys: "/", label: t("watchlists:keyboardShortcuts.focusSearch", "Focus search") },
            { keys: "?", label: t("watchlists:keyboardShortcuts.showHelp", "Show shortcuts") }
          ].map((shortcut) => (
            <div key={shortcut.keys} className="flex items-center justify-between gap-3">
              <span>{shortcut.label}</span>
              <kbd className="rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-xs">
                {shortcut.keys}
              </kbd>
            </div>
          ))}
        </div>

        <div className="space-y-2 border-t border-border pt-3">
          <div className="font-medium text-text">
            {t("watchlists:keyboardShortcuts.readerTitle", "Updates reader shortcuts")}
          </div>
          {[
            { keys: "j / k", label: t("watchlists:items.shortcuts.nextPrevious", "Move to next or previous update in the list.") },
            { keys: "m", label: t("watchlists:items.shortcuts.toggleReviewed", "Mark the selected update read or unread.") },
            { keys: "s", label: t("watchlists:items.shortcuts.toggleQueue", "Star or toggle report queue for the selected update.") },
            { keys: "c", label: t("watchlists:items.shortcuts.chat", "Open Chat about the selected update.") },
            { keys: "o", label: t("watchlists:items.shortcuts.openOriginal", "Open the selected update in a new tab.") },
            { keys: "Shift + A", label: t("watchlists:items.shortcuts.markPageRead", "Mark all visible updates on this page as read.") }
          ].map((shortcut) => (
            <div key={shortcut.keys} className="flex items-center justify-between gap-3">
              <span>{shortcut.label}</span>
              <kbd className="rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-xs">
                {shortcut.keys}
              </kbd>
            </div>
          ))}
        </div>
      </div>
    </Modal>
  </>
)
