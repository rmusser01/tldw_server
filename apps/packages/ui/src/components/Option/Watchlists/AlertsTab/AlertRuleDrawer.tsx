import React from "react"
import { Button, Drawer, Input, Select } from "antd"
import type { TFunction } from "i18next"
import { Badge } from "@/components/ui/primitives"
import type {
  WatchlistContentAlertMatchMode,
  WatchlistContentAlertRule,
  WatchlistContentAlertRuleCreate,
  WatchlistContentAlertRuleKind,
  WatchlistContentAlertSeverity
} from "@/types/watchlists"
import {
  ExpiryInput,
  formatLocalDateTimeInput,
  storedExpiry
} from "./AlertLifecycle"
import { RuleAssistant } from "./RuleAssistant"
import { RuleTrial } from "./RuleTrial"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"

export interface AlertRuleFormState {
  id: number | null
  name: string
  rule_kind: WatchlistContentAlertRuleKind
  match_mode: WatchlistContentAlertMatchMode
  pattern: string
  severity: WatchlistContentAlertSeverity
  sourceTags: string[]
  constraints?: WatchlistContentAlertRule["source_constraints"]
  metadata?: WatchlistContentAlertRule["metadata"]
  snoozeUntil?: string | null
  expiresUtc?: string
}

export interface AlertRuleDrawerProps {
  open: boolean
  formRef: React.RefObject<HTMLDivElement>
  ruleForm: AlertRuleFormState
  ruleFormError: string | null
  regexValidationError: string | null
  ruleSaving: boolean
  advancedRuleOptionsOpen: boolean
  onAdvancedRuleOptionsToggle: (open: boolean) => void
  ruleKindOptions: Array<{ value: WatchlistContentAlertRuleKind; label: string }>
  severityOptions: Array<{ value: WatchlistContentAlertSeverity; label: string }>
  matchModeOptions: Array<{ value: WatchlistContentAlertMatchMode; label: string }>
  matchModeExactLabel: string
  patternPlaceholder: string
  availableSourceTagOptions: Array<{ value: string; label: string }>
  fixedScopeNode: React.ReactNode
  ruleTestSample: string
  onRuleTestSampleChange: (value: string) => void
  sampleTestResult: { matched: boolean; matchText?: string | null }
  selectedWatchlistId: number | null
  draft: WatchlistContentAlertRuleCreate
  snooze: string | null | undefined
  formatTimestamp: (value: string | null | undefined) => string
  ruleDraft: React.ReactNode
  onUpdateField: <K extends keyof AlertRuleFormState>(
    field: K,
    value: AlertRuleFormState[K]
  ) => void
  onApplyStarterPhrase: (phrase: string) => void
  onApplyAssistantPhrase: (phrase: string) => void
  normalizeSourceTags: (tags: string[]) => string[]
  onSave: () => void
  onCancel: () => void
  t: TFunction<["watchlists", "common"]>
}

export const AlertRuleDrawer: React.FC<AlertRuleDrawerProps> = ({
  open,
  formRef,
  ruleForm,
  ruleFormError,
  regexValidationError,
  ruleSaving,
  advancedRuleOptionsOpen,
  onAdvancedRuleOptionsToggle,
  ruleKindOptions,
  severityOptions,
  matchModeOptions,
  matchModeExactLabel,
  patternPlaceholder,
  availableSourceTagOptions,
  fixedScopeNode,
  ruleTestSample,
  onRuleTestSampleChange,
  sampleTestResult,
  selectedWatchlistId,
  draft,
  snooze,
  formatTimestamp,
  ruleDraft,
  onUpdateField,
  onApplyStarterPhrase,
  onApplyAssistantPhrase,
  normalizeSourceTags,
  onSave,
  onCancel,
  t
}) => {
  const { isConstrained } = useWatchlistsViewport()
  return (
  <Drawer
    rootClassName="watchlists-portal"
    open={open}
    onClose={onCancel}
    size={isConstrained ? "100%" : 560}
    destroyOnHidden
    title={
      ruleForm.id != null
        ? t("watchlists:alerts.editRuleTitle", "Edit alert rule")
        : t("watchlists:alerts.createRule", "Create rule")
    }
  >
    <div
      className="space-y-4 text-text"
      ref={formRef}
      data-testid="watchlists-alert-rule-form"
    >
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 [&>label]:min-w-0">
        <label className="text-sm font-medium text-text sm:col-span-2">
          {t("watchlists:alerts.form.name", "Rule name")}
          <Input
            aria-label={t("watchlists:alerts.form.name", "Rule name")}
            className="mt-1"
            autoFocus
            data-rule-name
            maxLength={200}
            aria-invalid={!!ruleFormError && !ruleForm.name.trim()}
            aria-describedby={ruleFormError ? "rule-error" : undefined}
            value={ruleForm.name}
            placeholder={t("watchlists:alerts.form.namePlaceholder", "e.g., Critical CVE Watcher")}
            onChange={(event) => onUpdateField("name", event.currentTarget.value)}
          />
        </label>
        <label className="text-sm font-medium text-text">
          {t("watchlists:alerts.form.kind", "Rule kind")}
          <Select
            aria-label={t("watchlists:alerts.form.kind", "Rule kind")}
            className="mt-1 w-full"
            value={ruleForm.rule_kind}
            options={ruleKindOptions}
            onChange={(value) =>
              onUpdateField("rule_kind", value as WatchlistContentAlertRuleKind)
            }
          />
        </label>
        <label className="text-sm font-medium text-text">
          {t("watchlists:alerts.form.severity", "Severity")}
          <Select
            aria-label={t("watchlists:alerts.form.severity", "Severity")}
            className="mt-1 w-full"
            value={ruleForm.severity}
            options={severityOptions}
            onChange={(value) =>
              onUpdateField("severity", value as WatchlistContentAlertSeverity)
            }
          />
        </label>
        <label className="text-sm font-medium text-text sm:col-span-2">
          {t("watchlists:alerts.form.matchMode", "Match mode")}
          <Select
            aria-label={t("watchlists:alerts.form.matchMode", "Match mode")}
            className="mt-1 !h-auto min-h-8 w-full [&_.ant-select-content-has-value]:!whitespace-normal"
            value={ruleForm.rule_kind === "regex" ? "regex" : ruleForm.match_mode}
            aria-describedby="alert-match-description"
            virtual={false}
            optionRender={(option) => (
              <span className="block whitespace-normal break-words">{option.label}</span>
            )}
            options={matchModeOptions}
            disabled={ruleForm.rule_kind === "regex"}
            onChange={(value) =>
              onUpdateField("match_mode", value as WatchlistContentAlertMatchMode)
            }
          />
          <span
            id="alert-match-description"
            className="mt-1 block whitespace-normal text-xs font-normal text-text-muted"
          >
            {ruleForm.rule_kind !== "regex" && ruleForm.match_mode === "exact"
              ? matchModeExactLabel
              : t("watchlists:alerts.caseHint", "Ignores case by default.")}
          </span>
        </label>
        <label className="text-sm font-medium text-text sm:col-span-2">
          {t("watchlists:alerts.form.pattern", "Pattern")}
          <Input
            data-rule-pattern
            aria-label={t("watchlists:alerts.form.pattern", "Pattern")}
            className="mt-1"
            id="watchlists-alert-pattern"
            maxLength={1000}
            aria-invalid={
              !!regexValidationError || (!!ruleFormError && !ruleForm.pattern.trim())
            }
            aria-describedby={
              regexValidationError
                ? "rule-regex-error rule-help"
                : ruleFormError
                  ? "rule-error rule-help"
                  : "rule-help"
            }
            value={ruleForm.pattern}
            placeholder={patternPlaceholder}
            status={regexValidationError ? "error" : undefined}
            onChange={(event) => onUpdateField("pattern", event.currentTarget.value)}
          />
        </label>
      </div>

      <p id="rule-help" className="text-xs text-text-muted">
        {t(
          "watchlists:alerts.matchHelpHonest",
          "Matches against item title, summary, content, URL, and tags. Keyword/Phrase match text (whole-word in Exact mode), CVE/IOC enforce token boundaries, and Regex runs case-insensitive regular expressions."
        )}
      </p>

      {!ruleForm.pattern && ruleForm.id == null && (
        <div className="flex flex-wrap gap-2">
          {["release notes", "security update", "public consultation"].map((phrase) => (
            <Button key={phrase} size="small" onClick={() => onApplyStarterPhrase(phrase)}>
              {phrase}
            </Button>
          ))}
        </div>
      )}

      <details
        open={advancedRuleOptionsOpen}
        onToggle={(event) => onAdvancedRuleOptionsToggle(event.currentTarget.open)}
        className="rounded-lg border border-border bg-surface/60 p-3"
        data-testid="watchlists-alert-rule-advanced"
      >
        <summary className="cursor-pointer select-none text-sm font-medium text-text">
          {t("watchlists:alerts.form.advancedOptions", "Advanced scope, testing & lifecycle")}
        </summary>
        <div className="mt-3 space-y-3">
          <label className="block text-sm font-medium text-text">
            {t("watchlists:alerts.form.sourceTags", "Source tags")}
            <Select
              mode="tags"
              aria-label={t("watchlists:alerts.form.sourceTags", "Source tags")}
              className="mt-1 w-full"
              value={ruleForm.sourceTags}
              options={availableSourceTagOptions}
              placeholder={t("watchlists:alerts.form.sourceTagsPlaceholder", "advisory, cti")}
              onChange={(value) => onUpdateField("sourceTags", normalizeSourceTags(value))}
            />
          </label>
          {fixedScopeNode}
          {!ruleSaving && (
            <RuleAssistant
              key={ruleForm.id ?? "new"}
              onApply={(phrase) => {
                onApplyAssistantPhrase(phrase)
                document.getElementById("watchlists-alert-pattern")?.focus()
              }}
            />
          )}
          {/* Inline live pattern tester */}
          <div className="rounded-md border border-border bg-bg p-2.5">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <label className="flex-1 text-xs font-medium text-text-muted">
                {t("watchlists:alerts.form.testSampleLabel", "Test pattern against sample text")}
                <Input
                  size="small"
                  className="mt-1"
                  aria-label={t(
                    "watchlists:alerts.form.testSampleLabel",
                    "Test pattern against sample text"
                  )}
                  value={ruleTestSample}
                  onChange={(event) => onRuleTestSampleChange(event.currentTarget.value)}
                  placeholder={t(
                    "watchlists:alerts.form.testSamplePlaceholder",
                    "Paste a sample headline or snippet to preview matches..."
                  )}
                  data-testid="watchlists-alert-rule-test-input"
                />
              </label>
              <div
                className="shrink-0 pt-4 sm:pt-5"
                data-testid="watchlists-alert-rule-test-result"
              >
                {regexValidationError ? (
                  <Badge variant="danger" size="sm">
                    {t("watchlists:alerts.form.invalidRegexBadge", "Invalid regex")}
                  </Badge>
                ) : ruleTestSample.trim() && ruleForm.pattern.trim() ? (
                  sampleTestResult.matched ? (
                    <Badge variant="success" size="sm">
                      {t("watchlists:alerts.form.sampleMatched", "Matches: {{match}}", {
                        match: sampleTestResult.matchText || ruleForm.pattern.trim()
                      })}
                    </Badge>
                  ) : (
                    <Badge variant="secondary" size="sm">
                      {t("watchlists:alerts.form.sampleNoMatch", "No match")}
                    </Badge>
                  )
                ) : null}
              </div>
            </div>
          </div>

          {selectedWatchlistId != null && (
            <RuleTrial
              key={JSON.stringify(draft)}
              watchlistId={selectedWatchlistId}
              draft={draft}
            />
          )}
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <Button
              onClick={() =>
                onUpdateField(
                  "snoozeUntil",
                  snooze ? null : new Date(Date.now() + 86400000).toISOString()
                )
              }
            >
              {snooze
                ? t("watchlists:alerts.resume", "Resume notifications")
                : t("watchlists:alerts.snooze", "Snooze for 24 hours")}
            </Button>
            {snooze &&
              t("watchlists:alerts.until", "Notifications muted until {{time}}", {
                time: formatTimestamp(snooze)
              })}
            <span className="text-xs text-text-muted">
              {t(
                "watchlists:alerts.muteHint",
                "Save to apply. Matches still appear in the inbox during snooze."
              )}
            </span>
          </div>
          <ExpiryInput
            value={
              ruleForm.expiresUtc ??
              (() => {
                const existing = storedExpiry(ruleForm.metadata)
                return existing ? formatLocalDateTimeInput(existing) : ""
              })()
            }
            onChange={(value) => onUpdateField("expiresUtc", value)}
          />
        </div>
      </details>

      {regexValidationError && (
        <div
          className="text-sm text-danger"
          role="alert"
          id="rule-regex-error"
          data-testid="watchlists-alert-rule-regex-error"
        >
          {t(
            "watchlists:alerts.validation.invalidRegex",
            "Invalid regular expression: {{reason}}",
            { reason: regexValidationError }
          )}
        </div>
      )}
      {ruleFormError && !regexValidationError && (
        <div id="rule-error" className="text-sm text-danger" role="alert">
          {ruleFormError}
        </div>
      )}
      {ruleDraft}
      <div className="flex flex-wrap gap-2 pt-2">
        <Button
          type="primary"
          onClick={onSave}
          loading={ruleSaving}
          disabled={Boolean(regexValidationError)}
        >
          {t("watchlists:alerts.saveRule", "Save rule")}
        </Button>
        <Button disabled={ruleSaving} onClick={onCancel}>
          {t("common:cancel", "Cancel")}
        </Button>
      </div>
    </div>
  </Drawer>
  )
}
