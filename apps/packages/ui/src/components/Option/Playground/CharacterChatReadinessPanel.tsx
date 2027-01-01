import React from "react";
import { AlertTriangle, RefreshCw, Settings2, UserCircle2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  getCharacterChatReadinessCopy,
  type CharacterChatReadiness,
  type CharacterChatReadinessAction,
} from "@/utils/chat-model-availability";

export type MissingCharacterRecovery = {
  id: string;
  reason: "missing" | "load-error" | "setup-failed";
};

type CharacterChatReadinessPanelProps = {
  readiness: CharacterChatReadiness;
  characterName?: string | null;
  missingCharacter?: MissingCharacterRecovery | null;
  onAction: (action: CharacterChatReadinessAction) => void;
  onChooseCharacter?: () => void;
  onRetryMissingCharacter?: () => void;
};

const panelClass =
  "mx-auto mt-2 flex w-full max-w-[64rem] flex-wrap items-start justify-between gap-3 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-warn";
const messageClass =
  "flex min-w-0 flex-1 basis-48 items-start gap-2 [overflow-wrap:anywhere]";
const actionClass =
  "inline-flex min-h-7 min-w-0 max-w-full items-center gap-1 rounded-md border border-warn/40 bg-surface px-2 py-1 text-start text-caption font-medium text-text [overflow-wrap:anywhere] hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus";

export const CharacterChatReadinessPanel = ({
  readiness,
  characterName,
  missingCharacter,
  onAction,
  onChooseCharacter,
  onRetryMissingCharacter,
}: CharacterChatReadinessPanelProps) => {
  const { t } = useTranslation("playground");
  const statusLabel = t(
    "characterChatReadiness.statusLabel",
    "Character Chat setup status",
  );

  if (missingCharacter) {
    const title = missingCharacter.reason === "setup-failed" ? t(
      "characterChatReadiness.routeSetupFailed.title", "Character setup was not applied"
    ) : t(
      "characterChatReadiness.missingRestoredCharacter.title",
      {
        id: missingCharacter.id,
        defaultValue: "Character {{id}} could not be loaded",
      },
    ) as string;
    const description = missingCharacter.reason === "setup-failed" ? t(
      "characterChatReadiness.routeSetupFailed.description", "Your current chat and draft are still here. Review the setup error, then retry."
    ) : t(
      "characterChatReadiness.missingRestoredCharacter.description",
      "Choose another character or retry loading it.",
    ) as string;

    return (
      <section
        role="status"
        aria-live="polite"
        aria-atomic="true"
        aria-label={statusLabel}
        data-testid="character-chat-readiness-panel"
        className={panelClass}
      >
        <div className={messageClass}>
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <div className="min-w-0">
            <p className="text-body font-semibold text-text">{title}</p>
            <p className="mt-0.5 text-caption text-text-muted">{description}</p>
          </div>
        </div>
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
          <button
            type="button"
            className={actionClass}
            onClick={onChooseCharacter}
          >
            <UserCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            {t("characterChatReadiness.character.action", "Choose character")}
          </button>
          <button
            type="button"
            className={actionClass}
            onClick={onRetryMissingCharacter}
          >
            <RefreshCw className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            {t("common:retry", "Retry")}
          </button>
        </div>
      </section>
    );
  }

  if (readiness.status === "ready") {
    return null;
  }

  const copy = getCharacterChatReadinessCopy(readiness, t, {
    characterName,
  });

  return (
    <section
      role="status"
      aria-live="polite"
      aria-atomic="true"
      aria-label={statusLabel}
      data-testid="character-chat-readiness-panel"
      className={panelClass}
    >
      <div className={messageClass}>
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        <div className="min-w-0">
          <p className="text-body font-semibold text-text">{copy.title}</p>
          <p className="mt-0.5 text-caption text-text-muted">{copy.description}</p>
        </div>
      </div>
      {readiness.recommendedAction ? (
        <button
          type="button"
          className={actionClass}
          onClick={() => onAction(readiness.recommendedAction!)}
        >
          {readiness.recommendedAction === "choose-character" ? (
            <UserCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <Settings2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          {copy.actionLabel}
        </button>
      ) : null}
    </section>
  );
};
