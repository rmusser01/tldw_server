import React from "react";
import { SavedRoleplayLorePreview } from "./SavedRoleplayLorePreview";
import { ChevronDown, ChevronRight, ChevronUp } from "lucide-react";
import { useTranslation } from "react-i18next";
import { getDesignSystemState } from "@/design-system";
import { cockpitRailStyles } from "./playground-cockpit-rail-styles";
import type {
  PlaygroundCompositionPreviewEntry,
  PlaygroundCompositionPreviewEntryState,
  PlaygroundCompositionPreviewState,
  PlaygroundCompositionPreviewSummary,
} from "./playground-composition-preview";

export type PlaygroundCompositionPreviewProps = {
  summary: PlaygroundCompositionPreviewSummary;
  defaultOpen?: boolean;
};

type PreviewDesignSystemStateKey =
  | "ready"
  | "degraded"
  | "unavailable"
  | "loading"
  | "empty";

const previewStateKeyByPreviewState = {
  ready: "ready",
  planned: "empty",
  degraded: "degraded",
  unavailable: "unavailable",
} satisfies Record<
  PlaygroundCompositionPreviewState,
  PreviewDesignSystemStateKey
>;

const previewStateKeyByEntryState = {
  active: "ready",
  degraded: "degraded",
  unavailable: "unavailable",
  loading: "loading",
  disabled: "empty",
} satisfies Record<
  PlaygroundCompositionPreviewEntryState,
  PreviewDesignSystemStateKey
>;

const designSystemStateLabels = {
  ready: getDesignSystemState("ready").label,
  degraded: getDesignSystemState("degraded").label,
  unavailable: getDesignSystemState("unavailable").label,
  loading: getDesignSystemState("loading").label,
  empty: getDesignSystemState("empty").label,
} satisfies Record<PreviewDesignSystemStateKey, string>;

const stateClass = (state: PlaygroundCompositionPreviewEntryState) => {
  if (state === "active") return "border-border bg-surface2 text-text-muted";
  if (state === "degraded") return "border-warn/40 bg-warn/10 text-text";
  if (state === "unavailable") return "border-danger/40 bg-danger/10 text-text";
  if (state === "loading") return "border-primary/40 bg-primary/10 text-text";
  return "border-border bg-surface2 text-text-muted";
};

const overallLabel = (
  state: PlaygroundCompositionPreviewState,
  t: ReturnType<typeof useTranslation>["t"],
) => {
  const stateLabel =
    designSystemStateLabels[previewStateKeyByPreviewState[state]];
  if (state === "planned")
    return t("cockpit.compositionNotPreviewed", "Not previewed");
  if (state === "ready")
    return t("cockpit.compositionPreviewReady", "Preview ready");
  if (state === "degraded") return t("cockpit.compositionDegraded", stateLabel);
  return t("cockpit.compositionUnavailable", stateLabel);
};

const entryStateLabel = (
  state: PlaygroundCompositionPreviewEntryState,
  t: ReturnType<typeof useTranslation>["t"],
) => {
  const stateLabel =
    designSystemStateLabels[previewStateKeyByEntryState[state]];
  if (state === "active") return t("cockpit.selected", "Selected");
  if (state === "degraded") return t("cockpit.degraded", stateLabel);
  if (state === "unavailable") return t("cockpit.unavailable", stateLabel);
  if (state === "loading") return t("cockpit.loading", stateLabel);
  return t("cockpit.empty", stateLabel);
};

const pluralize = (count: number, singular: string, plural: string) =>
  `${count} ${count === 1 ? singular : plural}`;

const PreviewRow = ({
  entry,
}: {
  entry: PlaygroundCompositionPreviewEntry;
}) => {
  const { t } = useTranslation("playground");
  return (
    <li className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] gap-2 py-1.5">
      <div className="min-w-0 break-words">
        <p className="text-label font-semibold uppercase text-text-muted">
          {entry.label}
        </p>
        <p className="truncate text-body font-medium text-text">{entry.title}</p>
        {entry.detail ? (
          <p className="mt-0.5 line-clamp-2 text-caption text-text-muted">
            {entry.detail}
          </p>
        ) : null}
      </div>
      <span
        className={`max-w-24 self-start break-words rounded-full border px-1.5 py-0.5 text-caption font-medium ${stateClass(
          entry.state,
        )}`}
      >
        {entryStateLabel(entry.state, t)}
      </span>
    </li>
  );
};

export const PlaygroundCompositionPreview = ({
  summary,
  defaultOpen = true,
}: PlaygroundCompositionPreviewProps) => {
  const { t } = useTranslation("playground");
  const [sectionOpen, setSectionOpen] = React.useState(defaultOpen);
  const [open, setOpen] = React.useState(false);
  const bodyId = React.useId();
  const panelId = React.useId();
  const sectionToggleLabel = sectionOpen
    ? t("cockpit.collapseRailSection", "Collapse Request preview", {
        title: t("cockpit.requestPreview", "Request preview"),
      })
    : t("cockpit.expandRailSection", "Expand Request preview", {
        title: t("cockpit.requestPreview", "Request preview"),
      });
  const detailButtonLabel = open
    ? t("cockpit.hideCompositionDetails", "Hide composition details")
    : t("cockpit.showCompositionDetails", "Show composition details");
  const footprintItems =
    summary.footprint.providerMessageCount == null ||
    summary.footprint.previewSectionCount == null ||
    summary.footprint.contextPieceCount == null
      ? [
          t(
            "cockpit.footprintNotPreviewed",
            "Not previewed; actual request may include inherited character context.",
          ),
        ]
      : [
          pluralize(
            summary.footprint.providerMessageCount,
            "provider message",
            "provider messages",
          ),
          pluralize(
            summary.footprint.previewSectionCount,
            "preview section",
            "preview sections",
          ),
          pluralize(
            summary.footprint.contextPieceCount,
            "context piece",
            "context pieces",
          ),
        ];

  if (
    summary.footprint.warningCount != null &&
    summary.footprint.warningCount > 0
  ) {
    footprintItems.push(
      pluralize(summary.footprint.warningCount, "warning", "warnings"),
    );
  }

  return (
    <section
      aria-label={t(
        "cockpit.nextMessageComposition",
        "Next message composition",
      )}
      className={cockpitRailStyles.section}
    >
      <div className="flex flex-wrap items-start gap-2">
        <div className="min-w-0 flex-1 basis-24 break-words">
          <h2 className="text-body font-semibold text-text">
            {t("cockpit.requestPreview", "Request preview")}
          </h2>
          <p className="mt-1 text-body font-medium text-text">
            {t("cockpit.plannedNextMessage", "Planned next message")}
          </p>
          {sectionOpen && summary.settingsScopeLabel ? (
            <p className="mt-0.5 truncate text-caption text-text-muted">
              {t(
                "cockpit.settingsScope",
                `Scope: ${summary.settingsScopeLabel}`,
                {
                  scope: summary.settingsScopeLabel,
                },
              )}
            </p>
          ) : null}
        </div>
        <div className="ml-auto flex max-w-full items-start gap-2">
          <span
            className={`min-w-0 break-words rounded-full border px-2 py-0.5 text-caption font-semibold ${stateClass(
              summary.overallState === "ready"
                ? "active"
                : summary.overallState === "planned"
                  ? "disabled"
                  : summary.overallState,
            )}`}
          >
            {overallLabel(summary.overallState, t)}
          </span>
          <button
            type="button"
            className={cockpitRailStyles.collapseAction}
            aria-label={sectionToggleLabel}
            aria-expanded={sectionOpen}
            aria-controls={bodyId}
            onClick={() => setSectionOpen((value) => !value)}
          >
            {sectionOpen ? (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      <div
        id={bodyId}
        aria-hidden={!sectionOpen}
        className={sectionOpen ? undefined : "hidden"}
      >
        <ul className="mt-2 divide-y divide-border/60">
          {summary.entries.map((entry) => (
            <PreviewRow key={entry.id} entry={entry} />
          ))}
        </ul>

        <button
          type="button"
          className={`mt-2 max-w-full gap-1 text-left ${cockpitRailStyles.action}`}
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen((value) => !value)}
        >
          {open ? (
            <ChevronUp className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          <span className="min-w-0 break-words text-caption">{detailButtonLabel}</span>
        </button>

        {open ? (
          <div id={panelId} className="mt-3 space-y-3">
            <SavedRoleplayLorePreview />
            <div>
              <p className="text-label font-semibold uppercase text-text-muted">
                {t("cockpit.contextStack", "Context stack")}
              </p>
              {summary.contextStack.length > 0 ? (
                <ul className="mt-1 divide-y divide-border/60">
                  {summary.contextStack.map((entry) => (
                    <PreviewRow key={`stack-${entry.id}`} entry={entry} />
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-caption text-text-muted">
                  {t(
                    "cockpit.noAdditionalContextStack",
                    "No additional context sources selected.",
                  )}
                </p>
              )}
            </div>
            <div>
              <p className="text-label font-semibold uppercase text-text-muted">
                {t("cockpit.contextFootprint", "Context footprint")}
              </p>
              <ul className="mt-1 flex flex-wrap gap-1.5 text-caption text-text-muted">
                {footprintItems.map((item) => (
                  <li key={item} className={cockpitRailStyles.tag}>
                    {item}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
};
