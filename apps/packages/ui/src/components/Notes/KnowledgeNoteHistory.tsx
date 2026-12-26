import React from "react";
import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { buildMediaPermalinkSearch } from "@/components/Review/mediaPermalink";
import { buildDocumentWorkspacePath } from "@/routes/route-paths";
import { resolveKnowledgeNoteProvenance } from "@/utils/knowledge-note-provenance";
import {
  getKnowledgeAnswerTrustLabel,
  getKnowledgeTrustReasonMessage,
  isKnowledgeAnswerTrustState,
} from "@/components/Option/KnowledgeQA/trustState";

/** Retained references are descriptive text; only in-app media links open, external URLs stay copy-only. */
export function KnowledgeNoteHistory({ note }: { note: unknown }) {
  const { t } = useTranslation("option");
  const [copiedUrl, setCopiedUrl] = React.useState<string | null>(null);
  const { provenance } = resolveKnowledgeNoteProvenance(note);
  if (!provenance) return null;
  const sources =
    provenance.sources ??
    provenance.research?.sources.flatMap((source) => source.evidence.sources) ??
    [];
  const handleCopyUrl = async (url: string) => {
    try {
      await navigator.clipboard?.writeText(url);
      setCopiedUrl(url);
      window.setTimeout(() => {
        setCopiedUrl((current) => (current === url ? null : current));
      }, 2000);
    } catch {
      // Ignore clipboard denials in restricted contexts.
    }
  };
  return (
    <details className="mt-2 text-xs text-text-muted">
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
        {provenance.trust_reason_codes?.map((reason, index) => (
          <p key={index}>
            {getKnowledgeTrustReasonMessage(
              reason as Parameters<typeof getKnowledgeTrustReasonMessage>[0],
            ) || reason}
          </p>
        ))}
        {provenance.scope?.sources?.length ? (
          <p>
            {t("notesSearch.historyLibraries", "Library sources:")}{" "}
            {provenance.scope.sources.join(", ")}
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
                className="rounded-full border border-border bg-surface2 px-2 py-0.5 text-[11px] text-text"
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
                className="rounded-full border border-border bg-surface2 px-2 py-0.5 text-[11px] text-text"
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
            <p className="font-medium text-text">
              {source.title}
              {source.pageNumber ? ` · p. ${source.pageNumber}` : ""}
            </p>
            <p>{source.excerpt}</p>
            {source.mediaId != null && Number.isInteger(source.mediaId) && source.mediaId > 0 && (
              <Link
                className="mt-1 inline-block text-primary underline"
                aria-label={`${t("notesSearch.openSource", "Open source")}: ${source.title}`}
                to={
                  source.pageNumber
                    ? buildDocumentWorkspacePath({ mediaId: source.mediaId, page: source.pageNumber })
                    : `/media${buildMediaPermalinkSearch("", String(source.mediaId))}`
                }
              >
                {t("notesSearch.openSource", "Open source")}
              </Link>
            )}
            {source.url && (
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <span className="break-all font-mono text-[11px]">{source.url}</span>
                <button
                  type="button"
                  onClick={() => void handleCopyUrl(source.url!)}
                  className="rounded border border-border bg-surface px-1.5 py-0.5 text-[11px] text-text hover:bg-surface2"
                >
                  {copiedUrl === source.url
                    ? t("notesSearch.copiedUrl", "Copied")
                    : t("notesSearch.copyUrl", "Copy URL")}
                </button>
              </div>
            )}
          </blockquote>
        ))}
      </div>
    </details>
  );
}
