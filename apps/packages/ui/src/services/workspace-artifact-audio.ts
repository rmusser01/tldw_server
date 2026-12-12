import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { bgRequest } from "@/services/background-proxy";
import { watchChatAccountChanges } from "@/services/chat-account-boundary";
import {
  loadServicePromptSnapshot,
  type ServicePromptSnapshot,
} from "@/services/service-prompts";
import { readResponseHeader } from "@/services/tldw/domains/models-audio";
import { requestScopeFields } from "@/services/tldw/domains/service-prompts";
import type { AllowedPath } from "@/services/tldw/openapi-guard";
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error";
import {
  hasWorkspaceArtifactOrigin,
  getStoredWorkspaceFileRef,
  sameWorkspaceArtifactPayload,
} from "@/store/workspace-artifact-codec";
import { useWorkspaceStore } from "@/store/workspace";
import type { GeneratedArtifact } from "@/types/workspace";

export { getStoredWorkspaceAudioRef } from "@/store/workspace-artifact-codec";

/** Read an already-owned file; cached IDs and arbitrary URLs cannot supply authority. */
export const readStoredWorkspaceFile = async (
  artifact: GeneratedArtifact,
  options: {
    workspaceId: string;
    isCurrent: () => boolean;
    signal?: AbortSignal;
  },
): Promise<Blob> => {
  const ref = getStoredWorkspaceFileRef(artifact);
  const timeout = "sha256" in ref ? 120000 : 15000;
  const deadline = performance.now() + timeout;
  const controller = new AbortController();
  const signal = options.signal
    ? AbortSignal.any([controller.signal, options.signal])
    : controller.signal;
  let scope: ServicePromptSnapshot | undefined;
  const visible = () => {
    try {
      const state = useWorkspaceStore.getState();
      const current = getStoredWorkspaceFileRef(artifact);
      return (
        options.isCurrent() &&
        state.workspaceId === options.workspaceId &&
        state.generatedArtifacts.find((item) => item.id === artifact.id) ===
          artifact &&
        sameWorkspaceArtifactPayload(current, ref)
      );
    } catch {
      return false;
    }
  };
  const retire = () => controller.abort(createServicePromptScopeChangedError());
  const timer = setTimeout(
    () =>
      controller.abort(
        new DOMException(
          "Reading the saved file timed out.",
          "TimeoutError",
        ),
      ),
    timeout,
  );
  const stopAccount = watchChatAccountChanges((invalidated) => {
    if (invalidated) retire();
  });
  const stopStore = useWorkspaceStore.subscribe(() => {
    if (!visible()) retire();
  });
  try {
    signal.throwIfAborted();
    if (!visible()) throw createServicePromptScopeChangedError();
    scope = await loadServicePromptSnapshot([], { signal });
    const readSignal = AbortSignal.any([
      signal,
      scope.scopeSignal,
      scope.scopeInvalidatedSignal,
    ]);
    const assertCurrent = () => {
      readSignal.throwIfAborted();
      if (performance.now() >= deadline)
        throw new DOMException(
          "Reading the saved file timed out.",
          "TimeoutError",
        );
      if (
        !visible() ||
        !hasWorkspaceArtifactOrigin(
          artifact,
          scope!.scopeKey,
          options.workspaceId,
        )
      )
        throw createServicePromptScopeChangedError();
    };
    assertCurrent();
    const response = await bgRequest<{
      ok: boolean;
      data: ArrayBuffer;
      headers?: unknown;
    }>({
      path: ("sha256" in ref
        ? `/api/v1/workspaces/${encodeURIComponent(options.workspaceId)}/artifacts/${encodeURIComponent(ref.id)}/file?version=${ref.version}`
        : `/api/v1/storage/files/${ref.fileId}/download`) as AllowedPath,
      method: "GET",
      responseType: "arrayBuffer",
      maxResponseBytes: "sha256" in ref ? ref.size : undefined,
      returnResponse: true,
      ...requestScopeFields(scope.requestScope),
      abortSignal: readSignal,
      timeoutMs: Math.max(1, Math.ceil(deadline - performance.now())),
    });
    assertCurrent();
    const contentType = readResponseHeader(response?.headers, "Content-Type")
      ?.split(";", 1)[0]
      ?.trim()
      .toLowerCase();
    if (
      !response?.ok ||
      !(response.data instanceof ArrayBuffer) ||
      !response.data.byteLength ||
      !contentType ||
      ("sha256" in ref ? contentType !== ref.mimeType : !contentType.startsWith("audio/"))
    ) {
      throw new Error(
        "sha256" in ref ? "The saved Studio file is unavailable." : "Saved audio is unavailable.",
      );
    }
    if ("sha256" in ref) {
      if (response.data.byteLength !== ref.size)
        throw new Error("The saved Studio file size changed.");
      const digest = globalThis.crypto?.subtle
        ? new Uint8Array(await crypto.subtle.digest("SHA-256", response.data))
        : sha256(new Uint8Array(response.data));
      assertCurrent();
      if (bytesToHex(digest) !== ref.sha256)
        throw new Error("The saved Studio file checksum changed.");
    }
    return new Blob([response.data], { type: contentType });
  } finally {
    clearTimeout(timer);
    stopStore();
    stopAccount();
    scope?.release();
  }
};
