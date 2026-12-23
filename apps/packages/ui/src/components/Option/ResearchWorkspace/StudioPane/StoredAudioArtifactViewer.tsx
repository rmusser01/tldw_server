import React from "react";
import { Button } from "antd";
import { readStoredWorkspaceFile } from "@/services/workspace-artifact-audio";
import {
  readStoredDeck,
  studioMediaUrl,
  type StoredSlide,
  type StudioProject,
} from "@/services/workspace-artifact-deck";
import { watchChatAccountChanges } from "@/services/chat-account-boundary";
import { getStoredWorkspaceFileRef, sameWorkspaceArtifactPayload } from "@/store/workspace-artifact-codec";
import { useWorkspaceStore } from "@/store/workspace";
import type { GeneratedArtifact } from "@/types/workspace";

type SlidePreview = {
  slides: StoredSlide[];
  title?: string;
  description?: string | null;
  urls: ReadonlyMap<string, string>;
};

export function StoredSlides({ deck }: { deck: SlidePreview | StudioProject }) {
  const { slides, title, description } = deck;
  const [index, setIndex] = React.useState(0);
  const player = React.useRef<HTMLAudioElement>(null);
  const slide = slides[index];
  const narration = slide.metadata?.studio?.audio;
  React.useLayoutEffect(() => {
    const audio = player.current;
    return () => audio?.pause();
  }, [index]);

  return (
    <section aria-label="Saved presentation" className="space-y-3 text-sm text-text">
      {title && <h3 className="text-base font-semibold">{title}</h3>}
      {description && <p className="whitespace-pre-wrap text-text-muted">{description}</p>}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button disabled={!index} onClick={() => setIndex(index - 1)}>Previous slide</Button>
        <span aria-live="polite">Slide {index + 1} of {slides.length}</span>
        <Button disabled={index + 1 === slides.length} onClick={() => setIndex(index + 1)}>Next slide</Button>
      </div>
      <article key={index} className="space-y-3 rounded border border-border bg-surface p-3">
        {slide.title && <h4 className="text-base font-semibold">{slide.title}</h4>}
        {slide.content && <p className="whitespace-pre-wrap">{slide.content}</p>}
        {slide.metadata?.images?.map((image, position) => (
          <img
            key={position}
            src={
              "urls" in deck
                ? deck.urls.get(image.asset_ref)
                : (studioMediaUrl(deck, index, "image", position) ?? undefined)
            }
            alt={image.alt ?? `Slide ${index + 1} image ${position + 1}`}
            width={image.width ?? undefined}
            height={image.height ?? undefined}
            className="mx-auto max-h-[38vh] max-w-full object-contain"
          />
        ))}
        {narration && (
          <audio
            ref={player}
            controls
            preload="metadata"
            aria-label={`Slide ${index + 1} narration`}
            className="w-full"
            src={
              "urls" in deck
                ? deck.urls.get(narration.asset_ref)
                : (studioMediaUrl(deck, index, "audio") ?? undefined)
            }
          />
        )}
        {slide.speaker_notes && (
          <details>
            <summary className="cursor-pointer text-text-muted">Speaker notes</summary>
            <p className="mt-2 whitespace-pre-wrap">{slide.speaker_notes}</p>
          </details>
        )}
      </article>
    </section>
  );
}

export default function StoredMediaArtifactViewer({
  artifact,
  workspaceId,
  isCurrent,
}: {
  artifact: GeneratedArtifact;
  workspaceId: string;
  isCurrent: () => boolean;
}) {
  const [attempt, retry] = React.useReducer((value) => value + 1, 0);
  const [state, setState] = React.useState<{
    url?: string;
    deck?: SlidePreview;
    error?: string;
    retired?: boolean;
  }>({});
  React.useEffect(() => {
    let active = true;
    const urls = new Map<string, string>();
    let ref: ReturnType<typeof getStoredWorkspaceFileRef> | undefined;
    try {
      ref = getStoredWorkspaceFileRef(artifact);
    } catch {
      /* The reader presents the recoverable missing-file error. */
    }
    const controller = new AbortController();
    let stopAccount = () => {};
    let stopStore = () => {};
    const releaseUrls = () => {
      for (const url of urls.values()) URL.revokeObjectURL(url);
      urls.clear();
    };
    const retire = () => {
      if (!active) return;
      active = false;
      controller.abort();
      stopAccount();
      stopStore();
      releaseUrls();
      setState({
        retired: true,
        error:
          "This output or account changed. Reopen it to view the saved file.",
      });
    };
    const current = () => {
      const state = useWorkspaceStore.getState();
      if (
        !isCurrent() ||
        state.workspaceId !== workspaceId ||
        state.generatedArtifacts.find((item) => item.id === artifact.id) !==
          artifact
      )
        return false;
      try {
        return sameWorkspaceArtifactPayload(getStoredWorkspaceFileRef(artifact), ref);
      } catch {
        return ref === undefined;
      }
    };
    stopAccount = watchChatAccountChanges((invalidated) => {
      if (invalidated) retire();
    });
    stopStore = useWorkspaceStore.subscribe(() => {
      if (!current()) retire();
    });
    setState({});
    void (async () => {
      try {
        const blob = await readStoredWorkspaceFile(artifact, {
          workspaceId,
          isCurrent,
          signal: controller.signal,
        });
        if (!active) return;
        const deck = artifact.type === "slides"
          ? await readStoredDeck(blob, controller.signal)
          : undefined;
        if (!active) return;
        if (!current()) {
          retire();
          return;
        }
        if (deck) {
          for (const [ref, media] of deck.media)
            urls.set(ref, URL.createObjectURL(media));
          setState({ deck: {
            title: deck.title === artifact.title ? undefined : deck.title,
            description: deck.description,
            slides: deck.slides,
            urls,
          } });
        } else {
          const url = URL.createObjectURL(blob);
          urls.set("file", url);
          setState({ url });
        }
      } catch {
        releaseUrls();
        if (active && current())
          setState({
            error: artifact.type === "audio_overview"
              ? "Saved audio could not be loaded. Retry, reopen this output in the current account, or generate its audio again."
              : "Saved file could not be loaded. Reopen this output in the current account and retry.",
          });
        else if (active) retire();
      }
    })();
    return () => {
      active = false;
      controller.abort();
      stopAccount();
      stopStore();
      releaseUrls();
    };
  }, [artifact, workspaceId, isCurrent, attempt]);
  const label = artifact.type === "audio_overview" ? "audio" : "file";
  return (
    <div className="flex flex-col gap-4">
      {state.deck && <StoredSlides deck={state.deck} />}
      {state.url && (artifact.type === "infographic" ? (
        <img src={state.url} alt={artifact.title} className="mx-auto max-h-[64vh] max-w-full rounded" />
      ) : artifact.type === "video_overview" ? (
        <video aria-label={artifact.title} src={state.url} controls preload="metadata" className="max-h-[62vh] w-full" />
      ) : (
        <audio
          aria-label="Saved Audio Summary"
          controls
          className="w-full"
          src={state.url}
        />
      ))}
      {state.error ? (
        <div role="alert" className="space-y-2 text-sm">
          <p>{state.error}</p>
          {!state.retired && (
            <Button onClick={retry}>Retry loading {label}</Button>
          )}
        </div>
      ) : (
        !state.url && !state.deck && <p role="status">Loading saved {label}…</p>
      )}
      {!state.retired && artifact.content && (
        <details>
          <summary className="cursor-pointer text-sm text-text-muted">
            {label === "audio" ? "View Script" : "View text"}
          </summary>
          <div className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-surface2 p-2 text-sm">
            {artifact.content}
          </div>
        </details>
      )}
    </div>
  );
}
