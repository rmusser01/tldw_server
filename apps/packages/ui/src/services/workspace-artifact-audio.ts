import { bgRequest } from "@/services/background-proxy";
import { watchChatAccountChanges } from "@/services/chat-account-boundary";
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts";
import { readResponseHeader } from "@/services/tldw/domains/models-audio";
import { requestScopeFields } from "@/services/tldw/domains/service-prompts";
import type { AllowedPath } from "@/services/tldw/openapi-guard";
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error";
import {
  hasWorkspaceArtifactOrigin,
  getStoredWorkspaceFileRef,
  getWorkspaceProjectRef,
  sameWorkspaceArtifactPayload,
} from "@/store/workspace-artifact-codec";
import { useWorkspaceStore } from "@/store/workspace";
import type { GeneratedArtifact } from "@/types/workspace";
import { studioDigest } from "./workspace-artifact-deck";
import { hasCanonicalArtifactWorkspace } from "./workspace-artifact-persistence";

export { getStoredWorkspaceAudioRef } from "@/store/workspace-artifact-codec";

type FileOptions = {
  workspaceId: string;
  isCurrent: () => boolean;
  signal?: AbortSignal;
};

type FileAccess = {
  scope: ServicePromptSnapshot;
  signal: AbortSignal;
  assertCurrent: () => void;
  timeoutMs: () => number;
};

/** Keep the verified account and visible card pinned across reads, decoding and updates. */
export async function withWorkspaceFileAccess<T>(
  artifact: GeneratedArtifact | null,
  options: FileOptions,
  timeout: number,
  operation: (access: FileAccess) => Promise<T>,
): Promise<T> {
  const deadline = performance.now() + timeout;
  const controller = new AbortController();
  const signal = options.signal
    ? AbortSignal.any([controller.signal, options.signal])
    : controller.signal;
  let scope: ServicePromptSnapshot | undefined;
  const visible = () => {
    try {
      const state = useWorkspaceStore.getState();
      return (
        options.isCurrent() &&
        state.workspaceId === options.workspaceId &&
        (!artifact || state.generatedArtifacts.find((item) => item.id === artifact.id) === artifact)
      );
    } catch {
      return false;
    }
  };
  const retire = () => controller.abort(createServicePromptScopeChangedError());
  const timer = setTimeout(
    () => controller.abort(new DOMException("The Studio file request timed out.", "TimeoutError")),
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
    const accessSignal = AbortSignal.any([signal, scope.scopeSignal, scope.scopeInvalidatedSignal]);
    const assertCurrent = () => {
      accessSignal.throwIfAborted();
      if (performance.now() >= deadline)
        throw new DOMException("The Studio file request timed out.", "TimeoutError");
      if (
        !visible() ||
        (artifact && !hasWorkspaceArtifactOrigin(artifact, scope!.scopeKey, options.workspaceId)) ||
        ((!artifact || hasCanonicalArtifactWorkspace(options.workspaceId)) &&
          !hasCanonicalArtifactWorkspace(options.workspaceId, scope!.scopeKey))
      )
        throw createServicePromptScopeChangedError();
    };
    assertCurrent();
    return await operation({
      scope,
      signal: accessSignal,
      assertCurrent,
      timeoutMs: () => Math.max(1, Math.ceil(deadline - performance.now())),
    });
  } finally {
    clearTimeout(timer);
    stopStore();
    stopAccount();
    scope?.release();
  }
}

export function readStoredWorkspaceFile(
  artifact: GeneratedArtifact,
  options: FileOptions,
): Promise<Blob> {
  return decodeStoredWorkspaceFile(artifact, options, async (file) => file);
}

/** Read an already-owned file. Cached IDs and arbitrary URLs cannot supply authority. */
export async function decodeStoredWorkspaceFile<T>(
  artifact: GeneratedArtifact,
  options: FileOptions,
  decode: (file: Blob, signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const resolve = () =>
    artifact.type === "slides" && artifact.versionMetadata?.studioFile === undefined
      ? getWorkspaceProjectRef(artifact)
      : getStoredWorkspaceFileRef(artifact);
  const ref = resolve();
  const timeout = "sha256" in ref ? 120000 : 15000;
  return withWorkspaceFileAccess(
    artifact,
    {
      ...options,
      isCurrent: () => options.isCurrent() && sameWorkspaceArtifactPayload(resolve(), ref),
    },
    timeout,
    async ({ scope, signal, assertCurrent, timeoutMs }) => {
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
        abortSignal: signal,
        timeoutMs: timeoutMs(),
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
      if ("sha256" in ref && ref.sha256 !== null) {
        if (response.data.byteLength !== ref.size)
          throw new Error("The saved Studio file size changed.");
        const digest = await studioDigest(new Uint8Array(response.data));
        assertCurrent();
        if (digest !== ref.sha256) throw new Error("The saved Studio file checksum changed.");
      }
      const file = new Blob([response.data], { type: contentType });
      const decoded = await decode(file, signal);
      assertCurrent();
      return decoded;
    },
  );
}
