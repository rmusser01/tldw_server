import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { z } from "zod";
import { arrayBufferToBase64, base64ToArrayBuffer } from "@/utils/compress";
import { newUuid } from "@/utils/uuid";

const MiB = 1024 * 1024;
const MAX_DECK_BYTES = 128 * MiB;
const MAX_STRUCTURE_BYTES = 4 * MiB;
const MAX_IMAGES = 10;
const reference = z.string().regex(/^sha256:[a-f0-9]{64}$/);
const dimension = z
  .int()
  .positive()
  .max(2 ** 31 - 1)
  .nullish();
const duration = z.number().min(1).max(300_000).nullish();
const image = z.strictObject({
  asset_ref: reference,
  alt: z.string().nullish(),
  width: dimension,
  height: dimension,
});
const studio = z.strictObject({
  transition: z.enum(["cut", "fade", "wipe", "zoom"]).optional(),
  timing_mode: z.enum(["auto", "manual"]).optional(),
  manual_duration_ms: duration,
  audio: z.strictObject({ asset_ref: reference, duration_ms: duration }).optional(),
});
const slide = z.strictObject({
  order: z.int().optional(),
  title: z.string().nullish(),
  layout: z.string().nullish(),
  content: z.string(),
  speaker_notes: z.string().nullish(),
  metadata: z
    .strictObject({
      images: z.array(image).max(MAX_IMAGES).optional(),
      studio: studio.optional(),
    })
    .optional(),
});
const deck = z.strictObject({
  title: z.string(),
  description: z.string().nullish(),
  theme: z.string().nullish(),
  slides: z.array(slide).min(1),
  assets: z
    .record(
      reference,
      z.strictObject({
        mime: z.string(),
        data_b64: z.string().min(1),
      }),
    )
    .optional(),
});

const originalIndex = Symbol("original-slide-position");
export type StoredSlide = z.infer<typeof slide> & { [originalIndex]?: number };
type MediaKind = "audio" | "image";
type Deck = z.infer<typeof deck>;
type Assets = NonNullable<Deck["assets"]>;
export type StudioMedia = { ref: string; asset: Assets[string] };

// Object spreads keep the draft identity and original sequence. JSON never includes them.
const draft = Symbol("presentation-draft");
export type StudioProject = Omit<Deck, "slides"> & {
  slides: StoredSlide[];
  [draft]?: { createId?: string; originalLength?: number };
};

export const newStudioSlide = (): StoredSlide => ({ title: "", content: "", speaker_notes: "" });
export const newStudioProject = (title = "Untitled presentation"): StudioProject => ({
  title,
  slides: [newStudioSlide()],
  [draft]: { createId: newUuid() },
});
export const studioCreationId = (project: StudioProject) => project[draft]?.createId;

// Keep signatures aligned with the Studio file contract, including embedded GIFs.
const signatures = new Map<string, (header: string) => boolean>([
  ["image/png", (s) => s.startsWith("\x89PNG\r\n\x1a\n")],
  ["image/jpeg", (s) => s.startsWith("\xff\xd8\xff")],
  ["image/gif", (s) => /^GIF8[79]a/.test(s)],
  ["image/webp", (s) => s.startsWith("RIFF") && s.slice(8) === "WEBP"],
  ["audio/wav", (s) => s.startsWith("RIFF") && s.slice(8) === "WAVE"],
  ["audio/mpeg", (s) => /^(?:ID3|\xff[\xfb\xf3\xf2\xfa])/.test(s)],
  ["audio/aac", (s) => /^(?:ADIF|\xff[\xf1\xf9])/.test(s)],
  ["audio/ogg", (s) => s.startsWith("OggS")],
  ["audio/opus", (s) => s.startsWith("OggS")],
  ["audio/flac", (s) => s.startsWith("fLaC")],
  ["audio/mp4", (s) => s.length === 12 && s.slice(4, 8) === "ftyp"],
]);

function mediaLimit(mime: string) {
  return (mime.startsWith("image/") ? 5 : 50) * MiB;
}

export async function studioDigest(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = globalThis.crypto?.subtle
    ? new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))
    : sha256(bytes);
  return bytesToHex(digest);
}

async function mediaReference(mime: string, bytes: Uint8Array<ArrayBuffer>) {
  const signature = signatures.get(mime);
  if (
    bytes.length > mediaLimit(mime) ||
    !signature?.(String.fromCharCode(...bytes.subarray(0, 12)))
  ) {
    throw new Error("Invalid slide media type or size.");
  }
  return "sha256:" + (await studioDigest(bytes));
}

async function verifyAsset(ref: string, mime: string, encoded: string) {
  if (
    !signatures.has(mime) ||
    encoded.length > 4 * Math.ceil(mediaLimit(mime) / 3) ||
    encoded.length % 4 ||
    /\s/.test(encoded)
  ) {
    throw new Error("Invalid saved slide media.");
  }
  const bytes = new Uint8Array(base64ToArrayBuffer(encoded));
  if ((await mediaReference(mime, bytes)) !== ref) {
    throw new Error("Saved slide media checksum changed.");
  }
  return bytes;
}

function linkedAssets({ slides, assets }: Deck) {
  const used = new Set<string>();
  const checkLink = (ref: string, kind: MediaKind) => {
    if (!assets?.[ref]?.mime.startsWith(kind + "/")) throw new Error("Invalid saved slide link.");
    used.add(ref);
  };
  for (const { metadata } of slides) {
    for (const item of metadata?.images ?? []) checkLink(item.asset_ref, "image");
    const audio = metadata?.studio?.audio;
    if (audio) checkLink(audio.asset_ref, "audio");
  }
  return used;
}

async function verifyDeck(project: Deck, signal: AbortSignal, media?: Map<string, Blob>) {
  const { assets } = project;
  const used = linkedAssets(project);
  if (!assets) return;
  if (!used.size || Object.keys(assets).length !== used.size)
    throw new Error("Unexpected saved slide media.");
  for (const ref of used) {
    const { mime, data_b64 } = assets[ref];
    const bytes = await verifyAsset(ref, mime, data_b64);
    signal.throwIfAborted();
    media?.set(ref, new Blob([bytes], { type: mime }));
  }
}

/** Validate the same self-contained file for the editor and viewer. */
export async function readStudioProject(
  file: Blob,
  signal: AbortSignal,
  media?: Map<string, Blob>,
): Promise<StudioProject> {
  if (file.type.split(";", 1)[0].trim() !== "application/json" || file.size > MAX_DECK_BYTES)
    throw new Error("Invalid saved presentation.");
  const text = await file.text();
  signal.throwIfAborted();
  let structureBytes = file.size;
  if (structureBytes > MAX_STRUCTURE_BYTES) {
    for (const match of text.matchAll(/"data_b64"\s*:\s*"([A-Za-z0-9+/=]+)"/g))
      structureBytes -= match[1].length;
    if (structureBytes > MAX_STRUCTURE_BYTES)
      throw new Error("Saved presentation exceeds the text limit.");
  }
  const project = deck.parse(JSON.parse(text));
  await verifyDeck(project, signal, media);
  project.slides.forEach((item, index) => Object.assign(item, { [originalIndex]: index }));
  return { ...project, [draft]: { originalLength: project.slides.length } };
}

export async function readStoredDeck(file: Blob, signal: AbortSignal) {
  const media = new Map<string, Blob>();
  const { slides, title, description } = await readStudioProject(file, signal, media);
  return { slides, title, description, media };
}

const mediaTypes = new Map(
  Object.entries({
    jpg: "image/jpeg",
    jpeg: "image/jpeg",
    png: "image/png",
    gif: "image/gif",
    webp: "image/webp",
    wav: "audio/wav",
    mp3: "audio/mpeg",
    flac: "audio/flac",
    m4a: "audio/mp4",
    opus: "audio/opus",
    ogg: "audio/ogg",
    aac: "audio/aac",
  }),
);
const aliases = new Map(
  Object.entries({
    "audio/x-wav": "audio/wav",
    "audio/mp3": "audio/mpeg",
    "audio/x-m4a": "audio/mp4",
    "image/jpg": "image/jpeg",
  }),
);

export async function prepareStudioMedia(file: File, kind: MediaKind): Promise<StudioMedia> {
  const mime = mediaTypes.get(file.name.match(/\.([a-z0-9]+)$/i)?.[1].toLowerCase() ?? "");
  const type = file.type.split(";", 1)[0].trim().toLowerCase();
  if (!mime?.startsWith(kind + "/") || (type && (aliases.get(type) ?? type) !== mime))
    throw new Error("Choose a supported slide " + kind + " file.");
  if (!file.size || file.size > mediaLimit(mime))
    throw new Error(
      kind === "image" ? "Choose an image up to 5 MiB." : "Choose audio up to 50 MiB.",
    );
  const bytes = await file.arrayBuffer();
  const ref = await mediaReference(mime, new Uint8Array(bytes));
  return { ref, asset: { mime, data_b64: arrayBufferToBase64(bytes) } };
}

function pruneAssets(project: StudioProject): StudioProject {
  const used = linkedAssets(project);
  const { assets, ...rest } = project;
  if (!assets || !used.size) return rest;
  const retained = Object.entries(assets).filter(([ref]) => used.has(ref));
  const size = retained.reduce((total, [, asset]) => total + asset.data_b64.length, 0);
  if (size > MAX_DECK_BYTES) throw new Error("Presentations can contain up to 128 MiB.");
  return { ...rest, assets: Object.fromEntries(retained) };
}

/** Copy only the affected link. Other uses of a shared asset keep their metadata. */
export function changeStudioSlideMedia(
  project: StudioProject,
  slideIndex: number,
  kind: MediaKind,
  media: StudioMedia | null,
  imageIndex?: number,
): StudioProject {
  const slides = [...project.slides];
  const target = slides[slideIndex];
  if (!target) throw new Error("Choose an existing slide.");
  const metadata = { ...target.metadata };
  const assets = { ...project.assets };
  if (media) {
    const previous = assets[media.ref];
    if (
      !media.asset.mime.startsWith(kind + "/") ||
      (previous && previous.mime !== media.asset.mime)
    )
      throw new Error("Inconsistent slide media.");
    assets[media.ref] = media.asset;
  }
  if (kind === "image") {
    const images = [...(metadata.images ?? [])];
    if (imageIndex === undefined && media) {
      if (images.length >= MAX_IMAGES) throw new Error("A slide can have up to ten images.");
      images.push({ asset_ref: media.ref });
    } else {
      if (imageIndex === undefined || !images[imageIndex])
        throw new Error("Choose an existing image.");
      if (media && images[imageIndex].asset_ref === media.ref) return project;
      if (media) images[imageIndex] = { asset_ref: media.ref };
      else images.splice(imageIndex, 1);
    }
    metadata.images = images;
  } else {
    metadata.studio = { ...metadata.studio };
    if (media && metadata.studio.audio?.asset_ref === media.ref) return project;
    if (media) metadata.studio.audio = { asset_ref: media.ref };
    else delete metadata.studio.audio;
  }
  slides[slideIndex] = { ...target, metadata };
  return pruneAssets({ ...project, assets, slides });
}

export function studioMediaUrl(
  project: StudioProject,
  slideIndex: number,
  kind: MediaKind,
  imageIndex = 0,
): string | null {
  const metadata = project.slides[slideIndex]?.metadata;
  const link = kind === "image" ? metadata?.images?.[imageIndex] : metadata?.studio?.audio;
  const asset = link && project.assets?.[link.asset_ref];
  if (!asset || !signatures.has(asset.mime) || !asset.mime.startsWith(kind + "/")) return null;
  return "data:" + asset.mime + ";base64," + asset.data_b64;
}

/** Save one bounded JSON document, preserving the source ordering on text-only changes. */
export async function encodeStudioProject(
  project: StudioProject,
  signal: AbortSignal,
): Promise<string> {
  signal.throwIfAborted();
  const keepOrder =
    project[draft]?.originalLength === project.slides.length &&
    project.slides.every((item, index) => item[originalIndex] === index);
  const document = deck.parse(pruneAssets(project));
  if (!keepOrder)
    document.slides.forEach((item, index) => {
      item.order = index;
    });
  const body = JSON.stringify(document);
  const size = new Blob([body]).size;
  const inlineSize = Object.values(document.assets ?? {}).reduce(
    (sum, item) => sum + item.data_b64.length,
    0,
  );
  if (size > MAX_DECK_BYTES || size - inlineSize > MAX_STRUCTURE_BYTES)
    throw new Error("Presentations can contain up to 4 MiB of text and 128 MiB in total.");
  await verifyDeck(document, signal);
  return body;
}
