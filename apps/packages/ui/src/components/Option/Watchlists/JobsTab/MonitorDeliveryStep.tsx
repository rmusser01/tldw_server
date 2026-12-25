import React from "react"
import { Button, Input, InputNumber, Select, Switch } from "antd"
import { ChevronRight } from "lucide-react"
import type { TFunction } from "i18next"
import type { WatchlistOutputPreset } from "@/types/watchlists"
import { WatchlistsHelpTooltip } from "../shared"
import { AudioProviderNotice } from "../shared/AudioProviderNotice"
import type { DurationInputValue, DurationUnit } from "./duration-utils"
import { MonitorRetentionSection } from "./MonitorAdvancedSection"

export type MonitorAuthoringMode = "basic" | "advanced"
export type MonitorEmailBodyFormat = "auto" | "text" | "html"
export type MonitorOutputFormat = "md" | "html"
export type MonitorOutputPresetId = "briefing_md" | "newsletter_html" | "mece_md"

export interface MonitorDeliveryStepProps {
  t: TFunction
  authoringMode: MonitorAuthoringMode
  savedOutputPresets: WatchlistOutputPreset[]
  selectedSavedOutputPreset: WatchlistOutputPreset | null
  savedOutputPresetsLoading: boolean
  savedOutputPresetsError: string | null
  outputPresetName: string
  onOutputPresetNameChange: (name: string) => void
  outputPresetBusy: "apply" | "save" | "update" | "delete" | null
  onSavedOutputPresetSelect: (presetId: number | undefined) => void
  onApplySavedOutputPreset: () => void
  onSaveOutputPreset: () => void
  onUpdateOutputPreset: () => void
  onDeleteOutputPreset: () => void
  outputPreset: MonitorOutputPresetId | undefined
  onOutputPresetChange: (preset: MonitorOutputPresetId) => void
  onApplyPreset: (preset: MonitorOutputPresetId | undefined) => void
  outputTemplateName: string | undefined
  onOutputTemplateNameChange: (value: string | undefined) => void
  templateOptions: Array<{ value: string; label: string }>
  outputTemplateFormat: MonitorOutputFormat | undefined
  onOutputTemplateFormatChange: (value: MonitorOutputFormat | undefined) => void
  retentionDefaultDuration: DurationInputValue
  onRetentionDefaultDurationChange: React.Dispatch<React.SetStateAction<DurationInputValue>>
  retentionDefaultSeconds: number | null
  retentionTemporaryDuration: DurationInputValue
  onRetentionTemporaryDurationChange: React.Dispatch<React.SetStateAction<DurationInputValue>>
  retentionTemporarySeconds: number | null
  retentionUnitOptions: Array<{ value: DurationUnit; label: string }>
  deliveryEmailEnabled: boolean
  onDeliveryEmailEnabledChange: (checked: boolean) => void
  deliveryEmailRecipients: string[]
  onDeliveryEmailRecipientsChange: (recipients: string[]) => void
  invalidEmailRecipients: string[]
  deliveryEmailSubject: string
  onDeliveryEmailSubjectChange: (subject: string) => void
  deliveryEmailBodyFormat: MonitorEmailBodyFormat
  onDeliveryEmailBodyFormatChange: (format: MonitorEmailBodyFormat) => void
  deliveryEmailAttachFile: boolean
  onDeliveryEmailAttachFileChange: (checked: boolean) => void
  deliveryChatbookEnabled: boolean
  onDeliveryChatbookEnabledChange: (checked: boolean) => void
  deliveryChatbookTitle: string
  onDeliveryChatbookTitleChange: (title: string) => void
  deliveryChatbookConversationId: number | null
  onDeliveryChatbookConversationIdChange: (id: number | null) => void
  deliveryChatbookDescription: string
  onDeliveryChatbookDescriptionChange: (description: string) => void
  audioBriefingEnabled: boolean
  onAudioBriefingToggle: (checked: boolean) => void
  audioVoice: string
  onAudioVoiceChange: (voice: string) => void
  audioSpeed: number
  onAudioSpeedChange: (value: number | null) => void
  audioSpeedMin: number
  audioSpeedMax: number
  audioTargetMinutes: number
  onAudioTargetMinutesChange: (value: number | null) => void
  audioTargetMinutesMin: number
  audioTargetMinutesMax: number
  audioTestLoading: boolean
  audioTestError: string | null
  audioTestUrl: string | null
  onTestAudioSettings: () => void
  showAdvancedAudioOptions: boolean
  onToggleAdvancedAudioOptions: () => void
  audioBackgroundUri: string
  onAudioBackgroundUriChange: (uri: string) => void
  audioVoiceMapText: string
  onAudioVoiceMapTextChange: (text: string) => void
  defaultAudioVoice: string
}

export const MonitorDeliveryStep: React.FC<MonitorDeliveryStepProps> = ({
  t,
  authoringMode,
  savedOutputPresets,
  selectedSavedOutputPreset,
  savedOutputPresetsLoading,
  savedOutputPresetsError,
  outputPresetName,
  onOutputPresetNameChange,
  outputPresetBusy,
  onSavedOutputPresetSelect,
  onApplySavedOutputPreset,
  onSaveOutputPreset,
  onUpdateOutputPreset,
  onDeleteOutputPreset,
  outputPreset,
  onOutputPresetChange,
  onApplyPreset,
  outputTemplateName,
  onOutputTemplateNameChange,
  templateOptions,
  outputTemplateFormat,
  onOutputTemplateFormatChange,
  retentionDefaultDuration,
  onRetentionDefaultDurationChange,
  retentionDefaultSeconds,
  retentionTemporaryDuration,
  onRetentionTemporaryDurationChange,
  retentionTemporarySeconds,
  retentionUnitOptions,
  deliveryEmailEnabled,
  onDeliveryEmailEnabledChange,
  deliveryEmailRecipients,
  onDeliveryEmailRecipientsChange,
  invalidEmailRecipients,
  deliveryEmailSubject,
  onDeliveryEmailSubjectChange,
  deliveryEmailBodyFormat,
  onDeliveryEmailBodyFormatChange,
  deliveryEmailAttachFile,
  onDeliveryEmailAttachFileChange,
  deliveryChatbookEnabled,
  onDeliveryChatbookEnabledChange,
  deliveryChatbookTitle,
  onDeliveryChatbookTitleChange,
  deliveryChatbookConversationId,
  onDeliveryChatbookConversationIdChange,
  deliveryChatbookDescription,
  onDeliveryChatbookDescriptionChange,
  audioBriefingEnabled,
  onAudioBriefingToggle,
  audioVoice,
  onAudioVoiceChange,
  audioSpeed,
  onAudioSpeedChange,
  audioSpeedMin,
  audioSpeedMax,
  audioTargetMinutes,
  onAudioTargetMinutesChange,
  audioTargetMinutesMin,
  audioTargetMinutesMax,
  audioTestLoading,
  audioTestError,
  audioTestUrl,
  onTestAudioSettings,
  showAdvancedAudioOptions,
  onToggleAdvancedAudioOptions,
  audioBackgroundUri,
  onAudioBackgroundUriChange,
  audioVoiceMapText,
  onAudioVoiceMapTextChange,
  defaultAudioVoice
}) => (
  <div className="space-y-4">
    <div className="rounded-lg border border-border p-3">
      <div className="mb-3 text-sm font-medium">
        {t("watchlists:jobs.form.guidedPresets", "Guided presets")}
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_auto]">
        <Select
          aria-label={t("watchlists:jobs.form.guidedPresets", "Guided presets")}
          value={outputPreset}
          onChange={(value) => onOutputPresetChange(value as MonitorOutputPresetId)}
          options={[
            {
              value: "briefing_md",
              label: t("watchlists:jobs.form.presetBriefingMd", "Daily briefing (Markdown)")
            },
            {
              value: "newsletter_html",
              label: t("watchlists:jobs.form.presetNewsletterHtml", "Newsletter (HTML + email)")
            },
            {
              value: "mece_md",
              label: t("watchlists:jobs.form.presetMeceMd", "Structured review (Markdown)")
            }
          ]}
          placeholder={t("watchlists:jobs.form.presetPlaceholder", "Choose a preset")}
        />
        <Button onClick={() => onApplyPreset(outputPreset)} disabled={!outputPreset}>
          {t("watchlists:jobs.form.applyPreset", "Apply preset")}
        </Button>
      </div>
      <div className="mt-2 text-xs text-text-muted">
        {t(
          "watchlists:jobs.form.presetHint",
          "Presets prefill template and delivery defaults. Structured review groups content into non-overlapping sections for easier scanning."
        )}
      </div>
    </div>

    <details
      className="group rounded-lg border border-border"
      open={authoringMode === "advanced" || savedOutputPresets.length > 0 || Boolean(savedOutputPresetsError)}
    >
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2.5 text-sm font-medium text-text [&::-webkit-details-marker]:hidden">
        <span className="inline-flex items-center gap-1.5">
          <ChevronRight
            className="h-3.5 w-3.5 shrink-0 text-text-subtle transition-transform group-open:rotate-90"
            aria-hidden="true"
          />
          <span>{t("watchlists:jobs.form.savedOutputPresets", "Saved output presets")}</span>
        </span>
        <span className="text-xs font-normal text-text-muted">
          {savedOutputPresets.length > 0
            ? t("watchlists:jobs.form.savedPresetsCount", "{{count}} saved", { count: savedOutputPresets.length })
            : t("watchlists:jobs.form.savedPresetsOptional", "Optional")}
        </span>
      </summary>
      <div className="border-t border-border p-3">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_1fr]">
          <Select
            allowClear
            aria-label={t("watchlists:jobs.form.savedOutputPresets", "Saved output presets")}
            value={selectedSavedOutputPreset?.id}
            loading={savedOutputPresetsLoading}
            onChange={(value) =>
              onSavedOutputPresetSelect(typeof value === "number" ? value : undefined)
            }
            options={savedOutputPresets.map((preset) => ({
              label: preset.name,
              value: preset.id
            }))}
            placeholder={t("watchlists:jobs.form.savedOutputPresetPlaceholder", "Choose saved preset")}
            data-testid="job-form-output-preset-select"
          />
          <Input
            aria-label={t("watchlists:jobs.form.outputPresetName", "Preset name")}
            value={outputPresetName}
            onChange={(event) => onOutputPresetNameChange(event.target.value)}
            placeholder={t("watchlists:jobs.form.outputPresetName", "Preset name")}
            data-testid="job-form-output-preset-name-input"
          />
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Button
            onClick={onApplySavedOutputPreset}
            disabled={!selectedSavedOutputPreset || outputPresetBusy !== null}
            loading={outputPresetBusy === "apply"}
            data-testid="job-form-output-preset-apply-button"
          >
            {t("watchlists:jobs.form.applySavedOutputPreset", "Apply saved")}
          </Button>
          <Button
            onClick={onSaveOutputPreset}
            disabled={!outputPresetName.trim() || outputPresetBusy !== null}
            loading={outputPresetBusy === "save"}
            data-testid="job-form-output-preset-save-button"
          >
            {t("watchlists:jobs.form.saveOutputPreset", "Save current setup")}
          </Button>
          <Button
            onClick={onUpdateOutputPreset}
            disabled={!selectedSavedOutputPreset || outputPresetBusy !== null}
            loading={outputPresetBusy === "update"}
            data-testid="job-form-output-preset-update-button"
          >
            {t("watchlists:jobs.form.updateOutputPreset", "Update selected")}
          </Button>
          <Button
            danger
            onClick={onDeleteOutputPreset}
            disabled={!selectedSavedOutputPreset || outputPresetBusy !== null}
            loading={outputPresetBusy === "delete"}
            data-testid="job-form-output-preset-delete-button"
          >
            {t("watchlists:jobs.form.deleteOutputPreset", "Delete selected")}
          </Button>
        </div>
        <div className="mt-2 text-xs text-text-muted">
          {t(
            "watchlists:jobs.form.savedOutputPresetHint",
            "Presets reuse output, delivery, and audio settings only. Scope, filters, source rules, dedupe, and cadence stay unchanged."
          )}
        </div>
        {savedOutputPresetsError && (
          <div className="mt-2 text-xs text-danger" data-testid="job-form-output-preset-error">
            {savedOutputPresetsError}
          </div>
        )}
      </div>
    </details>

    <div className="rounded-lg border border-border p-3">
      <div className="flex items-center justify-between gap-3">
        <div>
          <div className="text-sm font-medium">
            {t("watchlists:jobs.form.createScheduledOutput", "Reports storage")}
          </div>
          <div id="job-form-report-output-description" className="text-xs text-text-muted">
            {t(
              "watchlists:jobs.form.createScheduledOutputHint",
              "Every briefing includes a required text report saved in Reports."
            )}
          </div>
        </div>
        <Switch
          checked
          disabled
          aria-label={t("watchlists:jobs.form.createScheduledOutput", "Reports storage")}
          aria-describedby="job-form-report-output-description"
          data-testid="job-form-create-scheduled-output-switch"
        />
      </div>
    </div>

    <div className="rounded-lg border border-border p-3">
      <div className="mb-3 flex items-center gap-1 text-sm font-medium">
        {t("watchlists:jobs.form.defaultTemplate", "Default template")}
        <WatchlistsHelpTooltip topic="jinja2" />
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div>
          <div className="mb-1 text-xs text-text-muted">
            {t("watchlists:jobs.form.defaultTemplateName", "Template name")}
          </div>
          <Select
            allowClear
            showSearch
            aria-label={t("watchlists:jobs.form.defaultTemplateName", "Template name")}
            value={outputTemplateName}
            options={templateOptions}
            optionFilterProp="label"
            placeholder={t("watchlists:jobs.form.defaultTemplatePlaceholder", "Select a template")}
            onChange={(value) => onOutputTemplateNameChange(value)}
          />
        </div>
        <p className="text-sm text-text-muted">
          {t(
            "watchlists:jobs.form.templateResolution",
            "Scheduled reports load the template by name. Changes to that template affect future reports, even if a version was previously saved."
          )}
        </p>
        <div>
          <div className="mb-1 text-xs text-text-muted">
            {t("watchlists:jobs.form.defaultTemplateFormat", "Default output format")}
          </div>
          <Select
            allowClear
            aria-label={t("watchlists:jobs.form.defaultTemplateFormat", "Default output format")}
            value={outputTemplateFormat}
            onChange={(value) => onOutputTemplateFormatChange(value as MonitorOutputFormat | undefined)}
            placeholder={t("watchlists:jobs.form.defaultTemplateFormatAuto", "Template/default")}
            options={[
              { value: "md", label: "Markdown (md)" },
              { value: "html", label: "HTML" }
            ]}
          />
        </div>
      </div>
    </div>

    {authoringMode === "advanced" && (
      <>
        <MonitorRetentionSection
          t={t}
          retentionDefaultDuration={retentionDefaultDuration}
          onRetentionDefaultDurationChange={onRetentionDefaultDurationChange}
          retentionDefaultSeconds={retentionDefaultSeconds}
          retentionTemporaryDuration={retentionTemporaryDuration}
          onRetentionTemporaryDurationChange={onRetentionTemporaryDurationChange}
          retentionTemporarySeconds={retentionTemporarySeconds}
          retentionUnitOptions={retentionUnitOptions}
        />

        <div className="rounded-lg border border-border p-3">
          <div className="mb-3 flex items-center justify-between gap-3">
            <div>
              <div id="job-form-email-delivery-label" className="text-sm font-medium">
                {t("watchlists:jobs.form.emailDelivery", "Email delivery")}
              </div>
              <div id="job-form-email-delivery-description" className="text-xs text-text-muted">
                {t(
                  "watchlists:accessibilityHardening.delivery.email",
                  "Send each report to the configured recipients when enabled."
                )}
              </div>
            </div>
            <Switch
              checked={deliveryEmailEnabled}
              onChange={onDeliveryEmailEnabledChange}
              aria-labelledby="job-form-email-delivery-label"
              aria-describedby="job-form-email-delivery-description"
            />
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div>
              <div className="mb-1 text-xs text-text-muted">
                {t("watchlists:jobs.form.emailRecipients", "Recipients")}
              </div>
              <Select
                mode="tags"
                aria-label={t("watchlists:jobs.form.emailRecipients", "Recipients")}
                value={deliveryEmailRecipients}
                onChange={onDeliveryEmailRecipientsChange}
                placeholder={t("watchlists:jobs.form.emailRecipientsPlaceholder", "Enter email addresses")}
                className="w-full"
                tokenSeparators={[","]}
                status={invalidEmailRecipients.length > 0 ? "error" : undefined}
              />
              {invalidEmailRecipients.length > 0 && (
                <div className="mt-1 text-xs text-danger">
                  {t(
                    "watchlists:jobs.form.emailRecipientsInvalidInline",
                    "Invalid addresses: {{emails}}",
                    { emails: invalidEmailRecipients.join(", ") }
                  )}
                </div>
              )}
            </div>
            <div>
              <div className="mb-1 text-xs text-text-muted">
                {t("watchlists:jobs.form.emailSubject", "Default subject")}
              </div>
              <Input
                aria-label={t("watchlists:jobs.form.emailSubject", "Default subject")}
                value={deliveryEmailSubject}
                onChange={(event) => onDeliveryEmailSubjectChange(event.target.value)}
                placeholder={t("watchlists:jobs.form.emailSubjectPlaceholder", "Defaults to output title")}
              />
            </div>
            <div>
              <div className="mb-1 text-xs text-text-muted">
                {t("watchlists:jobs.form.emailBodyFormat", "Body format")}
              </div>
              <Select
                aria-label={t("watchlists:jobs.form.emailBodyFormat", "Body format")}
                value={deliveryEmailBodyFormat}
                onChange={(value: MonitorEmailBodyFormat) => onDeliveryEmailBodyFormatChange(value)}
                options={[
                  { value: "auto", label: t("watchlists:jobs.form.emailBodyAuto", "Auto") },
                  { value: "text", label: t("watchlists:jobs.form.emailBodyText", "Text") },
                  { value: "html", label: t("watchlists:jobs.form.emailBodyHtml", "HTML") }
                ]}
              />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between rounded-md bg-surface px-3 py-2 text-sm">
            <span id="job-form-email-attach-label">
              {t("watchlists:jobs.form.emailAttachFile", "Attach output file")}
            </span>
            <Switch
              checked={deliveryEmailAttachFile}
              onChange={onDeliveryEmailAttachFileChange}
              aria-labelledby="job-form-email-attach-label"
            />
          </div>
        </div>

        <div className="rounded-lg border border-border p-3">
          <div className="mb-3 flex items-center justify-between gap-3">
            <div>
              <div id="job-form-chatbook-delivery-label" className="text-sm font-medium">
                {t("watchlists:jobs.form.chatbookDelivery", "Chatbook delivery")}
              </div>
              <div id="job-form-chatbook-delivery-description" className="text-xs text-text-muted">
                {t(
                  "watchlists:accessibilityHardening.delivery.chatbook",
                  "Publish each report to Chatbook when enabled."
                )}
              </div>
            </div>
            <Switch
              checked={deliveryChatbookEnabled}
              onChange={onDeliveryChatbookEnabledChange}
              aria-labelledby="job-form-chatbook-delivery-label"
              aria-describedby="job-form-chatbook-delivery-description"
            />
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <Input
              aria-label={t("watchlists:jobs.form.chatbookTitle", "Document title (optional)")}
              value={deliveryChatbookTitle}
              onChange={(event) => onDeliveryChatbookTitleChange(event.target.value)}
              placeholder={t("watchlists:jobs.form.chatbookTitle", "Document title (optional)")}
            />
            <InputNumber
              min={1}
              precision={0}
              aria-label={t("watchlists:jobs.form.chatbookConversationId", "Conversation ID (optional)")}
              value={deliveryChatbookConversationId}
              onChange={(value) =>
                onDeliveryChatbookConversationIdChange(
                  typeof value === "number" && value > 0 ? Math.floor(value) : null
                )
              }
              className="w-full"
              placeholder={t("watchlists:jobs.form.chatbookConversationId", "Conversation ID (optional)")}
            />
          </div>
          <Input.TextArea
            aria-label={t("watchlists:jobs.form.chatbookDescription", "Description (optional)")}
            value={deliveryChatbookDescription}
            onChange={(event) => onDeliveryChatbookDescriptionChange(event.target.value)}
            rows={2}
            className="mt-3"
            placeholder={t("watchlists:jobs.form.chatbookDescription", "Description (optional)")}
          />
        </div>
      </>
    )}

    <div className="rounded-lg border border-border p-3">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div id="job-form-audio-label" className="text-sm font-medium">
          {t("watchlists:jobs.form.audioBriefing", "Audio briefing")}
        </div>
        <Switch
          checked={audioBriefingEnabled}
          onChange={onAudioBriefingToggle}
          aria-labelledby="job-form-audio-label"
          aria-describedby="job-form-audio-description"
          data-testid="job-form-audio-enabled-switch"
        />
      </div>
      <div className="mb-3 empty:hidden">
        <AudioProviderNotice preserveContext />
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div>
          <div className="mb-1 text-xs text-text-muted">
            {t("watchlists:jobs.form.audioVoice", "Voice")}
          </div>
          <Select
            aria-label={t("watchlists:jobs.form.audioVoice", "Voice")}
            value={audioVoice}
            onChange={(value) => onAudioVoiceChange(String(value || defaultAudioVoice))}
            disabled={!audioBriefingEnabled}
            data-testid="job-form-audio-voice-select"
            options={[
              { value: "alloy", label: "Alloy" },
              { value: "nova", label: "Nova" },
              { value: "echo", label: "Echo" },
              { value: "fable", label: "Fable" },
              { value: "onyx", label: "Onyx" },
              { value: "shimmer", label: "Shimmer" }
            ]}
          />
        </div>
        <div>
          <div className="mb-1 text-xs text-text-muted">
            {t("watchlists:jobs.form.audioSpeed", "Speed")}
          </div>
          <InputNumber
            min={audioSpeedMin}
            max={audioSpeedMax}
            step={0.05}
            aria-label={t("watchlists:jobs.form.audioSpeed", "Speed")}
            value={audioSpeed}
            onChange={(value) => onAudioSpeedChange(typeof value === "number" ? value : null)}
            disabled={!audioBriefingEnabled}
            className="w-full"
            data-testid="job-form-audio-speed-input"
          />
        </div>
        <div>
          <div className="mb-1 text-xs text-text-muted">
            {t("watchlists:jobs.form.audioTargetMinutes", "Target duration (minutes)")}
          </div>
          <InputNumber
            min={audioTargetMinutesMin}
            max={audioTargetMinutesMax}
            precision={0}
            aria-label={t("watchlists:jobs.form.audioTargetMinutes", "Target duration (minutes)")}
            value={audioTargetMinutes}
            onChange={(value) => onAudioTargetMinutesChange(typeof value === "number" ? value : null)}
            disabled={!audioBriefingEnabled}
            className="w-full"
            data-testid="job-form-audio-target-minutes-input"
          />
        </div>
      </div>
      <div id="job-form-audio-description" className="mt-2 text-xs text-text-muted">
        {t(
          "watchlists:jobs.form.audioHint",
          "Enable spoken briefings alongside text outputs. Keep defaults for fastest setup."
        )}
      </div>
      <div className="mt-1 text-xs text-text-muted" data-testid="job-form-audio-practical-hint">
        {t(
          "watchlists:jobs.form.audioPracticalHint",
          "Practical default: Alloy voice at 1.0 speed and 8-minute target, then tune after your first run."
        )}
      </div>
      <div className="mt-1 text-xs text-text-muted" data-testid="job-form-audio-item-cap-hint">
        {t(
          "watchlists:jobs.form.audioItemCapHint",
          "Audio briefings currently include up to 100 items per run. Tighten filters for more focused narration."
        )}
      </div>
      <div className="mt-2 space-y-2 rounded-md border border-border bg-surface p-3">
        <Button
          type="default"
          onClick={onTestAudioSettings}
          disabled={!audioBriefingEnabled || audioTestLoading}
          loading={audioTestLoading}
          data-testid="job-form-audio-test-button"
        >
          {t("watchlists:jobs.form.audioTestButton", "Test audio settings")}
        </Button>
        <div className="text-xs text-text-muted" data-testid="job-form-audio-test-hint">
          {t(
            "watchlists:jobs.form.audioTestHint",
            "Generate a short sample so you can confirm voice and speed before saving."
          )}
        </div>
        {audioTestLoading && (
          <div className="text-xs text-text-muted" data-testid="job-form-audio-test-loading">
            {t("watchlists:jobs.form.audioTestLoading", "Generating sample audio...")}
          </div>
        )}
        {audioTestError && (
          <div className="text-xs text-danger" data-testid="job-form-audio-test-error">
            {audioTestError}
          </div>
        )}
        {audioTestUrl && !audioTestError && (
          <div className="space-y-2" data-testid="job-form-audio-test-success">
            <div className="text-xs text-text-muted">
              {t("watchlists:jobs.form.audioTestReady", "Sample ready. Listen before saving.")}
            </div>
            <audio controls preload="none" src={audioTestUrl} data-testid="job-form-audio-test-player">
              {t(
                "watchlists:outputs.audioPlayerUnsupported",
                "Your browser does not support audio playback."
              )}
            </audio>
          </div>
        )}
      </div>
      {authoringMode === "advanced" && (
        <>
          <div className="mt-2">
            <Button
              type="link"
              className="px-0"
              onClick={onToggleAdvancedAudioOptions}
            >
              {showAdvancedAudioOptions
                ? t("watchlists:jobs.form.hideAudioAdvanced", "Hide advanced audio options")
                : t("watchlists:jobs.form.showAudioAdvanced", "Show advanced audio options")}
            </Button>
          </div>
          {showAdvancedAudioOptions && (
            <div className="mt-2 space-y-3 rounded-md border border-border bg-surface p-3">
              <div>
                <div className="mb-1 text-xs text-text-muted">
                  {t("watchlists:jobs.form.audioBackgroundTrack", "Background track URI")}
                </div>
                <Input
                  aria-label={t("watchlists:jobs.form.audioBackgroundTrack", "Background track URI")}
                  value={audioBackgroundUri}
                  onChange={(event) => onAudioBackgroundUriChange(event.target.value)}
                  disabled={!audioBriefingEnabled}
                  placeholder={t(
                    "watchlists:jobs.form.audioBackgroundTrackPlaceholder",
                    "file:///path/to/bed.mp3"
                  )}
                />
              </div>
              <div>
                <div className="mb-1 text-xs text-text-muted">
                  {t("watchlists:jobs.form.audioVoiceMap", "Voice map (JSON)")}
                </div>
                <Input.TextArea
                  rows={3}
                  aria-label={t("watchlists:jobs.form.audioVoiceMap", "Voice map (JSON)")}
                  value={audioVoiceMapText}
                  onChange={(event) => onAudioVoiceMapTextChange(event.target.value)}
                  disabled={!audioBriefingEnabled}
                  placeholder={t(
                    "watchlists:jobs.form.audioVoiceMapPlaceholder",
                    '{ "HOST": "af_heart", "REPORTER": "am_adam" }'
                  )}
                />
              </div>
              <div className="text-xs text-text-muted">
                {t(
                  "watchlists:jobs.form.audioAdvancedHint",
                  "Use advanced options only if you need soundtrack mixing or custom speaker-to-voice assignments."
                )}
              </div>
            </div>
          )}
        </>
      )}
      {authoringMode === "basic" &&
        (audioBackgroundUri.trim().length > 0 || audioVoiceMapText.trim().length > 0) && (
          <div className="mt-2 text-xs text-text-muted">
            {t(
              "watchlists:jobs.form.modeHiddenSettingsNotice",
              "Advanced settings are preserved and will still apply, but they are hidden in Basic mode."
            )}
          </div>
        )}
    </div>
  </div>
)
