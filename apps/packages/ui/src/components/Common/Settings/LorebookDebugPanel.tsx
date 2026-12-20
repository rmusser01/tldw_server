import React from "react";
import { ChevronDown, ChevronUp, Download, RefreshCcw } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { formatServerRequestErrorToast } from "@/utils/server-error-message";
import { useTranslation } from "react-i18next";
import { message as staticMessage } from "antd";
import { useAnnouncingMessage } from "@/hooks/useAntdMessage";
import {
  tldwClient,
  type WorldBookProcessDiagnostic,
} from "@/services/tldw/TldwApiClient";
import { downloadBlob } from "@/utils/download-blob";
import {
  DEFAULT_LOREBOOK_TOKEN_BUDGET,
  detectLorebookKeywordConflicts,
  getLorebookBudgetStatus,
} from "@/utils/lorebook-debug";
import { DictionaryDebugPanel } from "./DictionaryDebugPanel";

type Props = {
  serverChatId: string | null;
  settingsFingerprint: string;
  serverChatAssistantKind?: "character" | "persona" | null;
  serverTurnDiagnostics?: WorldBookProcessDiagnostic[] | null;
  dictionaryIds?: number[];
  scanDepth?: number;
  tokenBudget?: number;
  recursiveScanning?: boolean;
};

type LorebookDiagnosticRow = WorldBookProcessDiagnostic & {
  worldBookName: string | null;
};

type LorebookDebugData = {
  entriesMatched: number;
  tokensUsed: number;
  booksUsed: number;
  tokenBudget: number;
  budgetExhausted: boolean;
  skippedEntriesDueToBudget: number;
  diagnostics: LorebookDiagnosticRow[];
  latestScanText: string;
  resolvedDictionaryIds: number[];
};

const EXPORT_DIAGNOSTICS_PAGE_SIZE = 200;
const EXPORT_DIAGNOSTICS_MAX_PAGES = 500;
const EXPORT_DIAGNOSTICS_CONCURRENCY = 4;

const normalizeCharacterId = (value: unknown): number | null => {
  if (typeof value === "number" && Number.isFinite(value) && Number.isInteger(value)) {
    return value;
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (/^\d+$/.test(trimmed)) {
      return Number.parseInt(trimmed, 10);
    }
  }
  return null;
};

const toLatestTurnScanText = (
  messages: Array<{ role?: string | null; content?: string | null }>,
): string => {
  const recent = messages
    .filter((msg) => {
      const role = String(msg.role || "").toLowerCase();
      if (role !== "user" && role !== "assistant") return false;
      return String(msg.content || "").trim().length > 0;
    })
    .slice(-8);

  return recent
    .map((msg) => `${String(msg.role || "user")}: ${String(msg.content || "")}`)
    .join("\n")
    .trim();
};

const activationReasonLabel = (
  reason: string,
  fallbackRegexMatch: boolean,
  t: ReturnType<typeof useTranslation>["t"],
): string => {
  if (reason === "depth") {
    return t("playground:composer.lorebookDebug.reasonDepth", {
      defaultValue: "Depth rule",
    });
  }
  if (reason === "regex_match" || fallbackRegexMatch) {
    return t("playground:composer.lorebookDebug.reasonRegex", {
      defaultValue: "Regex match",
    });
  }
  return t("playground:composer.lorebookDebug.reasonKeyword", {
    defaultValue: "Keyword match",
  });
};

export const LorebookDebugPanel: React.FC<Props> = ({
  serverChatId,
  settingsFingerprint,
  serverChatAssistantKind,
  serverTurnDiagnostics,
  dictionaryIds,
  scanDepth,
  tokenBudget,
  recursiveScanning,
}) => {
  const { t } = useTranslation(["playground", "common"]);
  const message = useAnnouncingMessage(staticMessage);
  const [open, setOpen] = React.useState(false);
  const [isExporting, setIsExporting] = React.useState(false);

  const normalizedDictionaryIds = React.useMemo(
    () =>
      Array.from(
        new Set(
          (dictionaryIds ?? []).filter(
            (id): id is number => Number.isInteger(id) && id > 0,
          ),
        ),
      ),
    [dictionaryIds],
  );

  const serverTurnDiagnosticsKey = React.useMemo(() => {
    if (!Array.isArray(serverTurnDiagnostics) || serverTurnDiagnostics.length === 0) {
      return "";
    }
    try {
      return JSON.stringify(serverTurnDiagnostics);
    } catch {
      return String(serverTurnDiagnostics.length);
    }
  }, [serverTurnDiagnostics]);

  const query = useQuery({
    queryKey: [
      "lorebookDebugPanel",
      serverChatId,
      serverChatAssistantKind,
      settingsFingerprint,
      normalizedDictionaryIds.join(","),
      scanDepth ?? null,
      tokenBudget ?? null,
      recursiveScanning ?? null,
      serverTurnDiagnosticsKey,
    ],
    enabled:
      open &&
      Boolean(serverChatId) &&
      serverChatAssistantKind !== "persona",
    queryFn: async (): Promise<LorebookDebugData> => {
      if (!serverChatId || serverChatAssistantKind === "persona") {
        return {
          entriesMatched: 0,
          tokensUsed: 0,
          booksUsed: 0,
          tokenBudget: tokenBudget ?? DEFAULT_LOREBOOK_TOKEN_BUDGET,
          budgetExhausted: false,
          skippedEntriesDueToBudget: 0,
          diagnostics: [],
          latestScanText: "",
          resolvedDictionaryIds: normalizedDictionaryIds,
        };
      }

      const chat = await tldwClient.getChat(serverChatId);
      const characterId = normalizeCharacterId(chat?.character_id);
      if (!characterId) {
        return {
          entriesMatched: 0,
          tokensUsed: 0,
          booksUsed: 0,
          tokenBudget: tokenBudget ?? DEFAULT_LOREBOOK_TOKEN_BUDGET,
          budgetExhausted: false,
          skippedEntriesDueToBudget: 0,
          diagnostics: [],
          latestScanText: "",
          resolvedDictionaryIds: normalizedDictionaryIds,
        };
      }

      const messages = await tldwClient.listChatMessages(serverChatId, {
        limit: 80,
        offset: 0,
      });
      const scanText = toLatestTurnScanText(messages);
      if (!scanText) {
        return {
          entriesMatched: 0,
          tokensUsed: 0,
          booksUsed: 0,
          tokenBudget: tokenBudget ?? DEFAULT_LOREBOOK_TOKEN_BUDGET,
          budgetExhausted: false,
          skippedEntriesDueToBudget: 0,
          diagnostics: [],
          latestScanText: "",
          resolvedDictionaryIds: normalizedDictionaryIds,
        };
      }

      // Read real conversation-level lorebook/dictionary settings instead of hardcoding scan_depth=3.
      let effectiveScanDepth = scanDepth ?? 3;
      let effectiveTokenBudget = tokenBudget ?? DEFAULT_LOREBOOK_TOKEN_BUDGET;
      let effectiveRecursive = recursiveScanning ?? true;
      let resolvedDictionaryIds = normalizedDictionaryIds;
      try {
        const settingsRes = await tldwClient.getChatSettings(serverChatId);
        const s = (settingsRes?.settings ?? {}) as Record<string, unknown>;
        if (typeof s.lorebook_scan_depth === "number" && s.lorebook_scan_depth > 0) {
          effectiveScanDepth = s.lorebook_scan_depth;
        }
        if (typeof s.lorebook_token_budget === "number" && s.lorebook_token_budget > 0) {
          effectiveTokenBudget = s.lorebook_token_budget;
        }
        if (typeof s.lorebook_recursive_scanning === "boolean") {
          effectiveRecursive = s.lorebook_recursive_scanning;
        }
        const ctxDicts = (s.conversationContext as Record<string, unknown> | undefined)
          ?.chat_dictionary_ids;
        const topDicts = s.chat_dictionary_ids;
        resolvedDictionaryIds = Array.from(
          new Set(
            [
              ...normalizedDictionaryIds,
              ...(Array.isArray(ctxDicts) ? ctxDicts : []),
              ...(Array.isArray(topDicts) ? topDicts : []),
            ].filter((id): id is number => typeof id === "number" && Number.isInteger(id) && id > 0),
          ),
        );
      } catch {
        // Best-effort settings read; keep prop defaults.
      }

      const response =
        Array.isArray(serverTurnDiagnostics) && serverTurnDiagnostics.length > 0
          ? (() => {
              const tokensUsedFromRows = serverTurnDiagnostics.reduce(
                (acc, row) => {
                  const rawCost =
                    typeof row.token_cost === "number"
                      ? row.token_cost
                      : Number((row as { tokens?: number }).tokens || 0);
                  return acc + (Number.isFinite(rawCost) ? rawCost : 0);
                },
                0,
              );
              const skippedFromRows = serverTurnDiagnostics.reduce(
                (acc, row) => {
                  const ext = row as {
                    skipped_due_to_budget?: boolean;
                    skipped_entries_due_to_budget?: number;
                    budget_skipped?: boolean;
                  };
                  if (typeof ext.skipped_entries_due_to_budget === "number") {
                    return Math.max(acc, ext.skipped_entries_due_to_budget);
                  }
                  return acc + (ext.skipped_due_to_budget || ext.budget_skipped ? 1 : 0);
                },
                0,
              );
              const budgetExhaustedFromRows =
                serverTurnDiagnostics.some((row) => {
                  const ext = row as {
                    budget_exhausted?: boolean;
                    skipped_due_to_budget?: boolean;
                    budget_skipped?: boolean;
                  };
                  return Boolean(
                    ext.budget_exhausted ||
                      ext.skipped_due_to_budget ||
                      ext.budget_skipped,
                  );
                }) ||
                skippedFromRows > 0 ||
                (effectiveTokenBudget > 0 &&
                  tokensUsedFromRows >= effectiveTokenBudget);
              return {
                entries_matched: serverTurnDiagnostics.length,
                tokens_used: tokensUsedFromRows,
                books_used: new Set(
                  serverTurnDiagnostics
                    .map((r) => r.world_book_id)
                    .filter((id): id is number => typeof id === "number"),
                ).size,
                token_budget: effectiveTokenBudget,
                budget_exhausted: budgetExhaustedFromRows,
                skipped_entries_due_to_budget: skippedFromRows,
                diagnostics: serverTurnDiagnostics,
              };
            })()
          : await tldwClient.processWorldBookContext({
              text: scanText,
              character_id: characterId,
              scan_depth: effectiveScanDepth,
              token_budget: effectiveTokenBudget,
              recursive_scanning: effectiveRecursive,
            });

      let worldBookNameById = new Map<number, string>();
      try {
        const books = await tldwClient.listCharacterWorldBooks(characterId);
        const list = Array.isArray(books) ? books : [];
        worldBookNameById = new Map<number, string>(
          list
            .map((book: any) => {
              const idRaw = book?.world_book_id ?? book?.id;
              const id = Number(idRaw);
              const name = String(book?.name || "").trim();
              if (!Number.isFinite(id) || name.length === 0) return null;
              return [id, name] as const;
            })
            .filter((pair): pair is readonly [number, string] => pair !== null),
        );
      } catch {
        // Best-effort enrichment only.
      }

      const diagnostics: LorebookDiagnosticRow[] = Array.isArray(
        response?.diagnostics,
      )
        ? response.diagnostics.map((entry) => ({
            ...entry,
            worldBookName:
              typeof entry.world_book_id === "number"
                ? worldBookNameById.get(entry.world_book_id) || null
                : null,
          }))
        : [];

      return {
        entriesMatched: Number(
          response?.entries_matched ?? diagnostics.length ?? 0,
        ),
        tokensUsed: Number(response?.tokens_used || 0),
        booksUsed: Number(response?.books_used || 0),
        tokenBudget:
          typeof response?.token_budget === "number"
            ? response.token_budget
            : DEFAULT_LOREBOOK_TOKEN_BUDGET,
        budgetExhausted: Boolean(response?.budget_exhausted),
        skippedEntriesDueToBudget: Number(
          response?.skipped_entries_due_to_budget || 0,
        ),
        diagnostics,
        latestScanText: scanText,
        resolvedDictionaryIds,
      };
    },
    staleTime: 5000,
  });

  const payload = query.data;
  const budgetStatus = React.useMemo(
    () =>
      payload
        ? getLorebookBudgetStatus({
            tokensUsed: payload.tokensUsed,
            tokenBudget: payload.tokenBudget,
            budgetExhausted: payload.budgetExhausted,
            skippedEntriesDueToBudget: payload.skippedEntriesDueToBudget,
          })
        : null,
    [payload],
  );
  const keywordConflicts = React.useMemo(
    () => detectLorebookKeywordConflicts(payload?.diagnostics),
    [payload?.diagnostics],
  );

  const handleExportDiagnostics = React.useCallback(async () => {
    if (!serverChatId || isExporting) return;

    setIsExporting(true);
    try {
      let totalTurnsWithDiagnostics = 0;
      let characterId: string | null = null;
      let turnsTruncated = false;
      const turns: Array<Record<string, unknown>> = [];
      const toExportTurn = (turn: any): Record<string, unknown> => ({
        turn_index: turn.turn_number,
        assistant_message_id: turn.message_id,
        assistant_created_at: turn.timestamp || null,
        assistant_preview: turn.message_preview,
        entries_matched: Array.isArray(turn.diagnostics)
          ? turn.diagnostics.length
          : 0,
        diagnostics: Array.isArray(turn.diagnostics) ? turn.diagnostics : [],
      });
      const appendBatch = (batch: any[]) => {
        for (const turn of batch) {
          turns.push(toExportTurn(turn));
        }
      };

      const firstPageResponse = await tldwClient.getChatLorebookDiagnostics(
        serverChatId,
        {
          page: 1,
          size: EXPORT_DIAGNOSTICS_PAGE_SIZE,
          order: "asc",
        },
      );

      totalTurnsWithDiagnostics = Number(
        firstPageResponse?.total_turns_with_diagnostics || 0,
      );
      characterId =
        firstPageResponse?.character_id !== undefined &&
        firstPageResponse?.character_id !== null
          ? String(firstPageResponse.character_id)
          : null;
      const firstBatch = Array.isArray(firstPageResponse?.turns)
        ? firstPageResponse.turns
        : [];
      appendBatch(firstBatch);

      if (totalTurnsWithDiagnostics > 0) {
        const totalPages = Math.ceil(
          totalTurnsWithDiagnostics / EXPORT_DIAGNOSTICS_PAGE_SIZE,
        );
        const cappedTotalPages = Math.min(
          totalPages,
          EXPORT_DIAGNOSTICS_MAX_PAGES,
        );
        if (totalPages > EXPORT_DIAGNOSTICS_MAX_PAGES) {
          turnsTruncated = true;
        }

        for (
          let startPage = 2;
          startPage <= cappedTotalPages;
          startPage += EXPORT_DIAGNOSTICS_CONCURRENCY
        ) {
          const endPage = Math.min(
            startPage + EXPORT_DIAGNOSTICS_CONCURRENCY - 1,
            cappedTotalPages,
          );
          const pageWindow = Array.from(
            { length: endPage - startPage + 1 },
            (_, offset) => startPage + offset,
          );
          const windowResponses = await Promise.all(
            pageWindow.map((page) =>
              tldwClient.getChatLorebookDiagnostics(serverChatId, {
                page,
                size: EXPORT_DIAGNOSTICS_PAGE_SIZE,
                order: "asc",
              }),
            ),
          );

          for (const windowResponse of windowResponses) {
            const batch = Array.isArray(windowResponse?.turns)
              ? windowResponse.turns
              : [];
            appendBatch(batch);
          }
        }

        if (turns.length > totalTurnsWithDiagnostics) {
          turns.length = totalTurnsWithDiagnostics;
        }
      } else {
        let page = 2;
        while (page <= EXPORT_DIAGNOSTICS_MAX_PAGES) {
          const response = await tldwClient.getChatLorebookDiagnostics(
            serverChatId,
            {
              page,
              size: EXPORT_DIAGNOSTICS_PAGE_SIZE,
              order: "asc",
            },
          );
          const batch = Array.isArray(response?.turns) ? response.turns : [];
          if (batch.length === 0) break;
          appendBatch(batch);
          if (batch.length < EXPORT_DIAGNOSTICS_PAGE_SIZE) break;
          page += 1;
        }
        if (page > EXPORT_DIAGNOSTICS_MAX_PAGES) {
          turnsTruncated = true;
        }
      }

      const exportPayload = {
        exported_at: new Date().toISOString(),
        chat_id: serverChatId,
        character_id: characterId,
        turns_total_with_diagnostics: totalTurnsWithDiagnostics,
        turns_exported: turns.length,
        turns_truncated: turnsTruncated,
        turns,
      };

      const blob = new Blob([JSON.stringify(exportPayload, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      downloadBlob(blob, `lorebook-diagnostics-${serverChatId}.json`);
    } catch (err) {
      message.error(
        formatServerRequestErrorToast(
          err,
          t("common:requestError.lorebookExportFailed", {
            defaultValue: "Could not export the lorebook log.",
          }),
          t,
        ),
      );
    } finally {
      setIsExporting(false);
    }
  }, [isExporting, message, serverChatId, t]);

  return (
    <div className="min-w-0 rounded-lg border border-border/60 bg-surface2/40 [overflow-wrap:anywhere]">
      <button
        type="button"
        className="flex w-full items-center justify-between px-3 py-2 text-left"
        onClick={() => setOpen((value) => !value)}
      >
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-text">
            {t("playground:composer.lorebookDebug.title", {
              defaultValue: "Lorebook Debug",
            })}
          </span>
          {payload && (
            <span className="rounded-full border border-border/60 bg-surface2 px-2 py-0.5 text-caption text-text-muted">
              {payload.tokensUsed}{" "}
              {t("playground:composer.lorebookDebug.tokensUsed", {
                defaultValue: "tokens",
              })}
            </span>
          )}
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 shrink-0 text-text-muted" />
        ) : (
          <ChevronDown className="h-4 w-4 shrink-0 text-text-muted" />
        )}
      </button>

      {open && (
        <div className="border-t border-border/60 px-3 py-3 text-xs">
          {!serverChatId && (
            <p className="text-text-muted">
              {t("playground:composer.lorebookDebug.serverBackedOnly", {
                defaultValue:
                  "Lorebook debug is available after this chat is saved to server.",
              })}
            </p>
          )}

          {serverChatAssistantKind === "persona" && (
            <p className="text-text-muted">
              {t("playground:composer.lorebookDebug.personaUnsupported", {
                defaultValue:
                  "Lorebook debug stays character-only for persona chats. Use Prompt preview to inspect persona exemplar guidance instead.",
              })}
            </p>
          )}

          {serverChatId && serverChatAssistantKind !== "persona" && (
            <>
              <div className="mb-2 flex items-center justify-end">
                <div className="inline-flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    className="inline-flex min-h-8 items-center gap-1 rounded-lg border border-border/60 px-2 py-1 text-control text-text-muted hover:border-primary/50 hover:text-text disabled:cursor-not-allowed disabled:opacity-50"
                    onClick={() => void query.refetch()}
                    disabled={query.isFetching || isExporting}
                  >
                    <RefreshCcw className="h-3 w-3" />
                    {t("common:refresh", { defaultValue: "Refresh" })}
                  </button>
                  <button
                    type="button"
                    className="inline-flex min-h-8 items-center gap-1 rounded-lg border border-border/60 px-2 py-1 text-control text-text-muted hover:border-primary/50 hover:text-text disabled:cursor-not-allowed disabled:opacity-50"
                    onClick={() => void handleExportDiagnostics()}
                    disabled={query.isFetching || isExporting}
                  >
                    <Download className="h-3 w-3" />
                    {t("playground:composer.lorebookDebug.export", {
                      defaultValue: "Export log",
                    })}
                  </button>
                </div>
              </div>

              {query.isLoading && (
                <p className="text-text-muted">
                  {t("playground:composer.lorebookDebug.loading", {
                    defaultValue: "Loading lorebook diagnostics...",
                  })}
                </p>
              )}

              {query.isError && (
                <p className="text-danger">
                  {t("playground:composer.lorebookDebug.error", {
                    defaultValue: "Failed to load lorebook diagnostics.",
                  })}
                </p>
              )}

              {!query.isLoading && !query.isError && payload && (
                <div className="space-y-3">
                  <div className="rounded-md border border-border/60 bg-surface2/70 px-2 py-1 text-text-muted">
                    {t("playground:composer.lorebookDebug.summary", {
                      defaultValue:
                        "{{entries}} entries · {{books}} books · {{tokens}} tokens",
                      entries: payload.entriesMatched,
                      books: payload.booksUsed,
                      tokens: payload.tokensUsed,
                    })}
                  </div>

                  {budgetStatus &&
                    (budgetStatus.budgetExhausted ||
                      budgetStatus.skippedEntriesDueToBudget > 0 ||
                      budgetStatus.isCaution) && (
                      <div className="rounded-md border border-warn/40 bg-warn/10 p-2 text-text">
                        <div className="mb-1 text-label font-semibold uppercase tracking-wide text-warn">
                          {t(
                            "playground:composer.lorebookDebug.budgetWarningTitle",
                            {
                              defaultValue: "Budget warning",
                            },
                          )}
                        </div>
                        <p>
                          {budgetStatus.budgetExhausted ||
                          budgetStatus.skippedEntriesDueToBudget > 0
                            ? t(
                                "playground:composer.lorebookDebug.budgetWarningExhausted",
                                {
                                  defaultValue:
                                    "Lorebook token budget is exhausted. {{skipped}} entries were skipped.",
                                  skipped:
                                    budgetStatus.skippedEntriesDueToBudget,
                                },
                              )
                            : t(
                                "playground:composer.lorebookDebug.budgetWarningCaution",
                                {
                                  defaultValue:
                                    "Lorebook token usage is near budget ({{used}}/{{budget}}).",
                                  used: budgetStatus.tokensUsed,
                                  budget: budgetStatus.tokenBudget,
                                },
                              )}
                        </p>
                      </div>
                    )}

                  {keywordConflicts.length > 0 && (
                    <div className="rounded-md border border-danger/40 bg-danger/10 p-2 text-text">
                      <div className="mb-1 text-label font-semibold uppercase tracking-wide text-danger">
                        {t("playground:composer.lorebookDebug.conflictsTitle", {
                          defaultValue: "Potential conflicts",
                        })}
                      </div>
                      <ul className="list-disc space-y-1 pl-4">
                        {keywordConflicts.map((conflict) => (
                          <li key={conflict.keyword}>
                            {t(
                              "playground:composer.lorebookDebug.conflictKeyword",
                              {
                                defaultValue:
                                  "Keyword '{{keyword}}' triggered {{count}} entries.",
                                keyword: conflict.keyword,
                                count: conflict.count,
                              },
                            )}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {payload.diagnostics.length === 0 ? (
                    <p className="text-text-muted">
                      {t("playground:composer.lorebookDebug.empty", {
                        defaultValue:
                          "No lorebook entries triggered for the latest turn.",
                      })}
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {payload.diagnostics.map((entry, index) => (
                        <div
                          key={`${entry.entry_id ?? "entry"}-${index}`}
                          className="rounded-md border border-border/60 bg-surface2/70 p-2"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2 text-caption text-text-muted">
                            <span>
                              {entry.worldBookName ||
                                t(
                                  "playground:composer.lorebookDebug.unknownBook",
                                  {
                                    defaultValue: "World book",
                                  },
                                )}{" "}
                              · #{entry.entry_id ?? "?"}
                            </span>
                            <span>{entry.token_cost} tokens</span>
                          </div>
                          <div className="mt-1 text-text">
                            {activationReasonLabel(
                              entry.activation_reason,
                              entry.regex_match,
                              t,
                            )}
                            {entry.keyword ? ` · ${entry.keyword}` : ""}
                            {typeof entry.depth_level === "number"
                              ? ` · depth ${entry.depth_level}`
                              : ""}
                          </div>
                          {entry.content_preview?.trim().length > 0 && (
                            <p className="mt-1 whitespace-pre-wrap text-text-subtle">
                              {entry.content_preview}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                  <DictionaryDebugPanel
                    sampleText={payload.latestScanText}
                    dictionaryIds={payload.resolvedDictionaryIds}
                    enabled={open}
                  />
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
};
