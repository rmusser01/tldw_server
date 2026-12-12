import React from "react";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GeneratedArtifact } from "@/types/workspace";
import StoredAudioArtifactViewer from "../StoredAudioArtifactViewer";

const io = vi.hoisted(() => ({
  read: vi.fn(),
  create: vi.fn(),
  revoke: vi.fn(),
  state: {
    workspaceId: "owned",
    generatedArtifacts: [] as GeneratedArtifact[],
  },
  storeListeners: new Set<() => void>(),
  accountListeners: new Set<(invalidated: boolean) => void>(),
}));
vi.mock("@/store/workspace", () => ({
  useWorkspaceStore: {
    getState: () => io.state,
    subscribe: (listener: () => void) => {
      io.storeListeners.add(listener);
      return () => io.storeListeners.delete(listener);
    },
  },
}));
vi.mock("@/services/chat-account-boundary", () => ({
  watchChatAccountChanges: (listener: (invalidated: boolean) => void) => {
    io.accountListeners.add(listener);
    return () => io.accountListeners.delete(listener);
  },
}));
vi.mock("@/services/workspace-artifact-audio", () => ({
  readStoredWorkspaceFile: io.read,
}));
const StandardURL = URL;
let artifact: GeneratedArtifact;
const blob = () =>
  new Blob([Uint8Array.from([1, 2, 3])], { type: "audio/wav" });
beforeEach(() => {
  io.read.mockReset();
  io.create.mockReset();
  io.revoke.mockReset();
  artifact = {
    id: "owned-audio",
    type: "audio_overview",
    title: "Rowan audio",
    status: "completed",
    content: "Selene tours start Friday at 18:00.",
    createdAt: new Date(),
    audioFormat: "wav",
    exportRefs: [
      {
        sourceType: "storage_file",
        fileId: 47,
        format: "wav",
        status: "ready",
      },
    ],
  };
  io.state = { workspaceId: "owned", generatedArtifacts: [artifact] };
  io.storeListeners.clear();
  io.accountListeners.clear();
  io.read.mockResolvedValue(blob());
  io.create.mockReturnValue("blob:owned-stored-audio");
  class TestURL extends StandardURL {
    static createObjectURL = io.create;
    static revokeObjectURL = io.revoke;
  }
  vi.stubGlobal("URL", TestURL);
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("stored Studio audio viewer", () => {
  it.each(["account", "workspace", "replacement", "file-reference"] as const)(
    "revokes already loaded audio immediately on %s retirement",
    async (reason) => {
      render(
        <StoredAudioArtifactViewer
          artifact={artifact}
          workspaceId="owned"
          isCurrent={() => true}
        />,
      );
      await screen.findByLabelText("Saved Audio Summary");
      act(() => {
        if (reason === "account")
          io.accountListeners.forEach((listener) => listener(true));
        else {
          if (reason === "workspace") io.state.workspaceId = "other";
          if (reason === "replacement")
            io.state.generatedArtifacts = [{ ...artifact }];
          if (reason === "file-reference") artifact.exportRefs![0].fileId = 48;
          io.storeListeners.forEach((listener) => listener());
        }
      });
      expect(screen.queryByLabelText("Saved Audio Summary")).toBeNull();
      expect(screen.queryByText(artifact.content!)).toBeNull();
      expect(io.revoke).toHaveBeenCalledExactlyOnceWith(
        "blob:owned-stored-audio",
      );
      expect(io.read).toHaveBeenCalledTimes(1);
    },
  );

  it("loads owned audio and revokes its URL on close", async () => {
    const view = render(
      <StoredAudioArtifactViewer
        artifact={artifact}
        workspaceId="owned"
        isCurrent={() => true}
      />,
    );
    expect(await screen.findByLabelText("Saved Audio Summary")).toHaveAttribute(
      "src",
      "blob:owned-stored-audio",
    );
    expect(io.read.mock.calls[0][1]).toMatchObject({
      workspaceId: "owned",
      signal: expect.any(AbortSignal),
    });
    const signal = io.read.mock.calls[0][1].signal;
    view.unmount();
    expect(signal.aborted).toBe(true);
    expect(io.revoke).toHaveBeenCalledExactlyOnceWith(
      "blob:owned-stored-audio",
    );
  });
  it.each(["close", "retired"] as const)(
    "does not publish a late read after %s",
    async (reason) => {
      let finish!: (value: Blob) => void;
      let current = true;
      io.read.mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      );
      const view = render(
        <StoredAudioArtifactViewer
          artifact={artifact}
          workspaceId="owned"
          isCurrent={() => current}
        />,
      );
      await waitFor(() => expect(io.read).toHaveBeenCalledTimes(1));
      if (reason === "close") view.unmount();
      else current = false;
      await act(async () => {
        finish(blob());
        await Promise.resolve();
      });
      expect(io.create).not.toHaveBeenCalled();
      if (reason === "retired") view.unmount();
    },
  );
  it("retains the script and permits one explicit loading Retry", async () => {
    io.read.mockRejectedValueOnce(new Error("Unavailable audio"));
    const view = render(
      <StoredAudioArtifactViewer
        artifact={artifact}
        workspaceId="owned"
        isCurrent={() => true}
      />,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent("Saved audio");
    expect(screen.getByText(artifact.content!)).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Retry loading audio" }),
    );
    expect(
      await screen.findByLabelText("Saved Audio Summary"),
    ).toBeInTheDocument();
    expect(io.read).toHaveBeenCalledTimes(2);
    view.unmount();
    expect(io.revoke).toHaveBeenCalledTimes(1);
  });
  it("shows a recoverable error if the browser cannot create an audio URL", async () => {
    io.create.mockImplementationOnce(() => {
      throw new Error("Controlled URL failure");
    });
    render(
      <StoredAudioArtifactViewer
        artifact={artifact}
        workspaceId="owned"
        isCurrent={() => true}
      />,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent("Saved audio");
    expect(screen.queryByLabelText("Saved Audio Summary")).toBeNull();
    expect(io.revoke).not.toHaveBeenCalled();
  });
  it("keeps a legacy script and recovery after an unrelated store notification", async () => {
    artifact.exportRefs = undefined;
    io.read.mockRejectedValueOnce(
      new Error("This output has no saved audio file"),
    );
    render(
      <StoredAudioArtifactViewer
        artifact={artifact}
        workspaceId="owned"
        isCurrent={() => true}
      />,
    );
    await screen.findByRole("alert");
    act(() => {
      io.storeListeners.forEach((listener) => listener());
    });
    expect(screen.getByText(artifact.content!)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Retry loading audio" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("alert")).not.toHaveTextContent("account changed");
    expect(io.create).not.toHaveBeenCalled();
  });
});

it.each([
  ["video_overview", "video/mp4", "Lesson.mp4", "video"],
  ["infographic", "image/webp", "Diagram.webp", "img"],
] as const)("previews the synced %s only while the account is current", async (type, mime, name, tag) => {
  artifact.type = type;
  artifact.workspaceArtifactId = "stored";
  artifact.workspaceArtifactVersion = 2;
  artifact.exportRefs = undefined;
  artifact.versionMetadata = {
    studioFile: { display_name: name, mime_type: mime, size_bytes: 3, sha256: "a".repeat(64) },
  };
  const view = render(
    <StoredAudioArtifactViewer artifact={artifact} workspaceId="owned" isCurrent={() => true} />,
  );
  await waitFor(() => expect(view.container.querySelector(tag)).toHaveAttribute("src", "blob:owned-stored-audio"));
  act(() => io.accountListeners.forEach((listener) => listener(true)));
  expect(io.revoke).toHaveBeenCalledTimes(1);
  expect(view.container.querySelector(tag)).toBeNull();
  view.unmount();
});

describe("stored Studio slide viewer", () => {
  const gif = "sha256:1e85ec81b9800b4c443d39caca0d0926089a3ac201120db1ceb45b93789480b8";
  const wav = "sha256:2c82737e3af5c64256a21ccf88a6a74f16bf342c469151e13216f9288134390e";
  const deck = () => ({
    title: "Site survey",
    slides: [
      {
        order: 1,
        title: "Arrival",
        content: "Begin at the gate",
        speaker_notes: "Pause before continuing",
        metadata: {
          images: [{ asset_ref: gif, alt: "Gate", width: 64, height: 48 }],
          studio: { audio: { asset_ref: wav, duration_ms: 1 } },
        },
      },
      {
        order: 2,
        title: "Departure",
        content: "Leave by the same gate",
        metadata: { images: [{ asset_ref: gif, alt: "Exit" }] },
      },
    ],
    assets: {
      [gif]: { mime: "image/gif", data_b64: "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==" },
      [wav]: { mime: "audio/wav", data_b64: "UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQIAAACAgg==" },
    },
  });
  const show = (value = deck(), type = "application/json") => {
    const file = new Blob([JSON.stringify(value)], { type });
    artifact.type = "slides";
    artifact.workspaceArtifactId = "saved-slides";
    artifact.workspaceArtifactVersion = 3;
    artifact.exportRefs = undefined;
    artifact.versionMetadata = {
      studioFile: {
        display_name: "Survey.json",
        mime_type: "application/json",
        size_bytes: file.size,
        sha256: "a".repeat(64),
      },
    };
    io.read.mockResolvedValue(file);
    io.create.mockImplementation((asset: Blob) => "blob:" + asset.type);
    return render(
      <StoredAudioArtifactViewer artifact={artifact} workspaceId="owned" isCurrent={() => true} />,
    );
  };

  it("opens a verified JSON deck when the Blob runtime adds its UTF-8 charset", async () => {
    show(deck(), "application/json;charset=utf-8");
    expect(await screen.findByRole("img", { name: "Gate" })).toBeVisible();
    expect(screen.getByLabelText("Slide 1 narration")).toHaveAttribute("src", "blob:audio/wav");
  });

  it("keeps the shared image and original narration on their own slides without autoplay", async () => {
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
    const view = show();
    const gate = await screen.findByRole("img", { name: "Gate" });
    expect(gate).toHaveAttribute("src", "blob:image/gif");
    expect(gate).toHaveAttribute("width", "64");
    expect(gate).toHaveAttribute("height", "48");
    expect(screen.getByText("Begin at the gate")).toBeVisible();
    expect(screen.getByText("Pause before continuing")).toBeInTheDocument();
    const audio = screen.getByLabelText("Slide 1 narration");
    expect(audio).toHaveAttribute("src", "blob:audio/wav");
    expect(audio).toHaveAttribute("controls");
    expect(audio).not.toHaveAttribute("autoplay");
    for (const [blob] of io.create.mock.calls) {
      const ref = blob.type === "audio/wav" ? wav : gif;
      expect(new Uint8Array(await blob.arrayBuffer())).toEqual(
        Uint8Array.from(atob(deck().assets[ref].data_b64), (char) => char.charCodeAt(0)),
      );
    }
    fireEvent.click(screen.getByRole("button", { name: "Next slide" }));
    expect(screen.getByText("Leave by the same gate")).toBeVisible();
    expect(screen.getByRole("img", { name: "Exit" })).toHaveAttribute("src", "blob:image/gif");
    expect(view.container.querySelector("audio")).toBeNull();
    expect(pause).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Previous slide" }));
    expect(screen.getByLabelText("Slide 1 narration")).not.toBe(audio);
    expect(io.read).toHaveBeenCalledTimes(1);
    expect(io.create).toHaveBeenCalledTimes(2);
    view.unmount();
    expect(pause).toHaveBeenCalledTimes(2);
    expect(io.revoke.mock.calls.flat().sort()).toEqual(["blob:audio/wav", "blob:image/gif"]);
  });

  it("stops narration and retires the entire deck after a version change", async () => {
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
    show();
    await screen.findByLabelText("Slide 1 narration");
    act(() => {
      artifact.workspaceArtifactVersion = 4;
      io.storeListeners.forEach((listener) => listener());
    });
    expect(screen.queryByText("Begin at the gate")).toBeNull();
    expect(screen.queryByRole("img")).toBeNull();
    expect(pause).toHaveBeenCalledOnce();
    expect(io.revoke).toHaveBeenCalledTimes(2);
    expect(io.read.mock.calls[0][1].signal.aborted).toBe(true);
  });

  it("discards a deck if the account changes while decoding the verified file", async () => {
    let finish!: (text: string) => void;
    const pending = new Promise<string>((resolve) => { finish = resolve; });
    const read = vi.spyOn(Blob.prototype, "text").mockReturnValueOnce(pending);
    show();
    await waitFor(() => expect(read).toHaveBeenCalledOnce());
    act(() => io.accountListeners.forEach((listener) => listener(true)));
    await act(async () => {
      finish(JSON.stringify(deck()));
      await pending;
    });
    expect(screen.getByRole("alert")).toHaveTextContent("account changed");
    expect(screen.queryByText("Begin at the gate")).toBeNull();
    expect(io.create).not.toHaveBeenCalled();
  });

  it("revokes partially allocated media if the browser rejects another URL", async () => {
    io.create.mockReturnValueOnce("blob:partial").mockImplementationOnce(() => {
      throw new Error("Cannot allocate another URL");
    });
    const view = show();
    expect(await screen.findByRole("alert")).toBeVisible();
    expect(view.container.querySelector("img, audio")).toBeNull();
    view.unmount();
    expect(io.revoke).toHaveBeenCalledExactlyOnceWith("blob:partial");
  });

  it.each(["digest", "signature", "role", "missing", "foreign", "unused", "too many images", "short wave"] as const)(
    "refuses the whole preview for a bad media link (%s)",
    async (kind) => {
      const value = deck();
      const images = value.slides[1].metadata.images;
      if (kind === "digest")
        value.assets[wav].data_b64 = "UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQIAAACAig==";
      if (kind === "signature") value.assets[gif].mime = "image/png";
      if (kind === "role") images[0].asset_ref = wav;
      if (kind === "missing") delete value.assets[wav];
      if (kind === "foreign") images[0].asset_ref = "https://example.invalid/image.jpg";
      if (kind === "unused") delete value.slides[0].metadata.studio;
      if (kind === "too many images") images.push(...Array(10).fill(images[0]));
      if (kind === "short wave") {
        const ref = "sha256:6359de82a9962ffb4ed8b85617a3a9538c4b1bcf81054fb201a47e09effac539";
        delete value.assets[wav];
        value.assets[ref] = { mime: "audio/wav", data_b64: "UklGRldBVkU=" };
        value.slides[0].metadata.studio.audio.asset_ref = ref;
      }
      const view = show(value);
      expect(await screen.findByRole("alert")).toBeVisible();
      expect(screen.queryByText("Begin at the gate")).toBeNull();
      expect(view.container.querySelector("img, audio")).toBeNull();
      expect(io.create).not.toHaveBeenCalled();
      expect(screen.getByRole("button", { name: "Retry loading file" })).toBeVisible();
    },
  );
});
