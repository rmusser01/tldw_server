import { CopyStatus, useCopyFailedHint } from "@/components/Common/CopyStatus";
import { useCopyFeedback } from "@/components/Common/useCopyFeedback";
import { useTranslation } from "react-i18next";
import { resolveKnowledgeNoteProvenance } from "@/utils/knowledge-note-provenance";
import { getRagSourceLabel, getRagSourceTranslationKey, isRagSource } from "@/services/rag/sourceMetadata";
import {
  getKnowledgeAnswerTrustLabel,
  getKnowledgeTrustReasonMessage,
  isKnowledgeAnswerTrustState,
} from "@/components/Option/KnowledgeQA/trustState";

function CopySourceUrl({ url }: { url: string }) {
  const { t } = useTranslation("option");
  const { copy, status, attempt } = useCopyFeedback(2000, url);
  const hint = useCopyFailedHint();
  return (
    <>
      <button
        type="button"
        onClick={() => void copy(url)}
        className="min-h-7 rounded-lg border border-border bg-surface px-1.5 py-0.5 text-control text-text hover:bg-surface2"
      >
        {t("notesSearch.copyUrl", "Copy URL")}
      </button>
      <CopyStatus
        status={status}
        attempt={attempt}
        copiedLabel={t("notesSearch.copiedUrl", "Copied")}
        failureHint={hint}
        className="empty:sr-only"
      />
    </>
  );
}

/** Retained references are descriptive text, never authority to fetch a source. */
export function KnowledgeNoteHistory({ note }: { note: unknown }) {
  const { t } = useTranslation(["option", "sidepanel"]);
  const { provenance } = resolveKnowledgeNoteProvenance(note);
  if (!provenance) return null;
  const sources =
    provenance.sources ??
    provenance.research?.sources.flatMap((source) => source.evidence.sources) ??
    [];
  const libraries = new Set(provenance.scope?.sources?.map(source =>
    isRagSource(source)
      ? t(getRagSourceTranslationKey(source), getRagSourceLabel(source))
      : t("notesSearch.historyOtherLibrary", "Other library")
  ));
  const warnings = new Set(provenance.trust_reason_codes?.map(reason =>
    getKnowledgeTrustReasonMessage(reason) ??
      t("notesSearch.historyUnknownWarning", "Notes could not interpret all the recorded warnings.")
  ));

  return (
    <details className="mt-2 text-caption text-text-muted">
      <summary className="cursor-pointer font-medium text-text">
        {t("notesSearch.sourceHistory", "Original source history")}
      </summary>
      <div
        className="mt-2 max-h-60 space-y-2 overflow-auto whitespace-pre-wrap break-words"
        tabIndex={0}
        role="region"
        aria-label={t("notesSearch.sourceHistory", "Original source history")}
      >
        <p>
          {t(
            "notesSearch.historyExplanation",
            "This history describes the original answer. Later edits do not verify it again.",
          )}
        </p>
        {provenance.question && <p className="font-medium text-text">{provenance.question}</p>}
        {isKnowledgeAnswerTrustState(provenance.trust_state) && (
          <p>{getKnowledgeAnswerTrustLabel(provenance.trust_state)}</p>
        )}
        {Array.from(warnings, warning => <p key={warning}>{warning}</p>)}
        {libraries.size > 0 ? (
          <p>
            {t("notesSearch.historyLibraries", "Library sources:")}{" "}
            {Array.from(libraries).join(", ")}
          </p>
        ) : null}
        {provenance.scope?.include_media_ids?.length ? (
          <div className="flex flex-wrap items-center gap-1">
            <span>{t("notesSearch.historyMedia", "Selected media:")}</span>
            <span className="sr-only">{provenance.scope.include_media_ids.join(", ")}</span>
            {provenance.scope.include_media_ids.map((id) => (
              <span
                key={`media-${id}`}
                aria-hidden="true"
                className="max-w-full break-words rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption text-text"
              >
                {id}
              </span>
            ))}
          </div>
        ) : null}
        {provenance.scope?.include_note_ids?.length ? (
          <div className="flex flex-wrap items-center gap-1">
            <span>{t("notesSearch.historyNotes", "Selected notes:")}</span>
            <span className="sr-only">{provenance.scope.include_note_ids.join(", ")}</span>
            {provenance.scope.include_note_ids.map((id) => (
              <span
                key={`note-${id}`}
                aria-hidden="true"
                className="max-w-full break-words rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption text-text"
              >
                {id}
              </span>
            ))}
          </div>
        ) : null}
        {provenance.scope?.keyword_filter ? (
          <p>
            {t("notesSearch.historyKeywords", "Keyword filter:")}{" "}
            {Array.isArray(provenance.scope.keyword_filter)
              ? provenance.scope.keyword_filter.join(", ")
              : provenance.scope.keyword_filter}
          </p>
        ) : null}
        {provenance.scope?.enable_web_fallback != null && (
          <p>
            {provenance.scope.enable_web_fallback
              ? t("notesSearch.historyWebAllowed", "Web fallback was allowed.")
              : t("notesSearch.historyWebOff", "Web fallback was off.")}
          </p>
        )}
        {sources.map((source, index) => (
          <blockquote key={index} className="rounded border border-border/70 border-l-2 border-l-border bg-surface2/40 p-2">
            <p className="font-medium text-text">{source.title}</p>
            <p>{source.excerpt}</p>
            {source.url && (
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <span className="min-w-0 break-all font-mono text-caption">{source.url}</span>
                <CopySourceUrl url={source.url} />
              </div>
            )}
          </blockquote>
        ))}
      </div>
    </details>
  );
}
