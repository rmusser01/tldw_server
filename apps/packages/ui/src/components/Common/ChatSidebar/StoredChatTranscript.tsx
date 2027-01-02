import React from "react";
import { useChatTurnSizes } from "@/hooks/useChatTurnSizes";
import { Image } from "antd";
import { useTranslation } from "react-i18next";
import type { Message } from "@/db/dexie/types";
import { formatChatMessageAuthorName, resolveStoredReplyModel } from "@/utils/chat-model-label";
import { ChatTranscriptLog, ChatTranscriptTurn } from "@/components/Common/ChatTranscriptLog";
import { decodeChatErrorPayload, isChatErrorRecord } from "@/utils/chat-error-payload";
import { formatChatErrorActionText } from "@/utils/chat-error-copy";
import { MarkdownPreview } from "@/components/Common/MarkdownPreview";

export function StoredChatTranscript({ messages }: { messages: readonly Message[] }) {
  const { t } = useTranslation("common");
  const sizes = useChatTurnSizes();
  const alternatives = React.useMemo(() => {
    const replies = new Map<string, Message[]>();
    for (const row of messages) {
      if (
        row.role !== "assistant" ||
        !row.parent_message_id ||
        row.messageType?.includes("compare") ||
        row.clusterId
      )
        continue;
      const group = replies.get(row.parent_message_id) ?? [];
      group.push(row);
      replies.set(row.parent_message_id, group);
    }
    return replies;
  }, [messages]);

  return (
    <ChatTranscriptLog
      messages={messages}
      isStreaming={false}
      stored
      label={t("common:chatSidebar.local.storedMessages", {
        defaultValue: "Stored messages",
      })}
      className="max-h-[55vh] space-y-4 overflow-y-auto"
    >
      {!messages.length && (
        <p role="status">
          {t("common:chatSidebar.local.noMessages", {
            defaultValue: "No stored messages in this chat.",
          })}
        </p>
      )}
      {messages.map((row, position) => {
        const textSize = row.role === "user" || row.role === "assistant" ? sizes[row.role] : undefined;
        const comparison =
          row.messageType?.includes("compare") || !!row.clusterId;
        const siblings =
          !comparison && row.parent_message_id
            ? (alternatives.get(row.parent_message_id) ?? [])
            : [];
        const role = t(`common:chatSidebar.local.roles.${row.role}`, {
          defaultValue: row.role,
        });
        const model = row.role === "assistant"
          ? formatChatMessageAuthorName(resolveStoredReplyModel(row))
          : "";
        const name = row.role === "assistant"
          ? formatChatMessageAuthorName(row.name)
          : row.name;
        const speaker = [...new Set([role, name, model].filter(Boolean))].join(", ");
        const images = [
          ...new Set([
            ...(row.images ?? []),
            ...(row.image ? [row.image] : []),
          ]),
        ].filter(Boolean);
        return (
          <ChatTranscriptTurn
            key={row.id}
            message={{ speaker, timestamp: row.createdAt }}
            position={position + 1}
            total={messages.length}
            className="min-w-0 border-b border-border pb-3 [overflow-wrap:anywhere]"
          >
            <p aria-hidden="true" className="text-sm font-semibold">
              {row.name || role}
              {row.name && row.name !== role && (
                <span className="ml-2 text-xs font-normal text-text-muted">
                  {role}
                </span>
              )}
            </p>
            {siblings.length > 1 && (
              <p className="text-xs text-text-muted">
                {t("common:chatSidebar.local.alternative", {
                  defaultValue:
                    "Alternative reply {{index}} of {{count}}",
                  index:
                    siblings.findIndex((other) => other.id === row.id) +
                    1,
                  count: siblings.length,
                })}
              </p>
            )}
            {comparison && (
              <p className="text-xs text-text-muted">
                {row.role === "assistant"
                  ? t("common:chatSidebar.local.comparison", {
                      defaultValue: "Comparison result",
                    })
                  : t("common:chatSidebar.local.comparisonPrompt", {
                      defaultValue: "Comparison prompt",
                    })}
              </p>
            )}
            {row.role === "assistant" && isChatErrorRecord(row.content) ? (
              <p className={textSize}>
                {formatChatErrorActionText(decodeChatErrorPayload(row.content), t)}
              </p>
            ) : (
              <MarkdownPreview
                content={row.content}
                nestHeadings
                size={textSize ? "base" : "sm"}
                className={textSize}
              />
            )}
            {images.map((src, index) => (
              <Image
                preview={false}
                key={src}
                src={src}
                loading="lazy"
                alt={t("common:chatSidebar.local.image", {
                  defaultValue: "Image {{index}} from {{speaker}}",
                  index: index + 1,
                  speaker: row.name || role,
                })}
                className="mt-2 max-w-full rounded"
              />
            ))}
          </ChatTranscriptTurn>
        );
      })}
    </ChatTranscriptLog>
  );
}
