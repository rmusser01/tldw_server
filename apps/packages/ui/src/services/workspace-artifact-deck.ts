import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { z } from "zod";
import { base64ToArrayBuffer } from "@/utils/compress";

const MiB = 1024 * 1024;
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
      images: z.array(image).max(10).optional(),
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

export type StoredSlide = z.infer<typeof slide>;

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

async function verifyAsset(ref: string, mime: string, encoded: string): Promise<Blob> {
  const signature = signatures.get(mime);
  const limit = (mime.startsWith("image/") ? 5 : 50) * MiB;
  if (
    !signature ||
    encoded.length > 4 * Math.ceil(limit / 3) ||
    encoded.length % 4 ||
    /\s/.test(encoded)
  ) {
    throw new Error("Invalid saved slide media.");
  }
  const bytes = new Uint8Array(base64ToArrayBuffer(encoded));
  if (bytes.length > limit || !signature(String.fromCharCode(...bytes.subarray(0, 12)))) {
    throw new Error("Invalid saved slide media type or size.");
  }
  const digest = globalThis.crypto?.subtle
    ? new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))
    : sha256(bytes);
  if ("sha256:" + bytesToHex(digest) !== ref) {
    throw new Error("Saved slide media checksum changed.");
  }
  return new Blob([bytes], { type: mime });
}

/** Verify all links before the viewer publishes any part of a saved deck. */
export async function readStoredDeck(file: Blob, signal: AbortSignal) {
  if (file.type.split(";", 1)[0].trim() !== "application/json" || file.size > 128 * MiB)
    throw new Error("Invalid saved presentation.");
  const text = await file.text();
  signal.throwIfAborted();
  let structureBytes = file.size;
  if (structureBytes > 4 * MiB) {
    for (const match of text.matchAll(/"data_b64"\s*:\s*"([A-Za-z0-9+/=]+)"/g))
      structureBytes -= match[1].length;
    if (structureBytes > 4 * MiB) throw new Error("Saved presentation exceeds the text limit.");
  }

  const { slides, assets, title, description } = deck.parse(JSON.parse(text));
  const used = new Set<string>();
  const checkLink = (ref: string, kind: "audio" | "image") => {
    if (!assets?.[ref]?.mime.startsWith(kind + "/")) throw new Error("Invalid saved slide link.");
    used.add(ref);
  };
  for (const { metadata } of slides) {
    for (const item of metadata?.images ?? []) checkLink(item.asset_ref, "image");
    const audio = metadata?.studio?.audio;
    if (audio) checkLink(audio.asset_ref, "audio");
  }
  if (assets && (!used.size || Object.keys(assets).length !== used.size))
    throw new Error("Unexpected saved slide media.");

  const media = new Map<string, Blob>();
  for (const ref of used) {
    const { mime, data_b64 } = assets[ref];
    media.set(ref, await verifyAsset(ref, mime, data_b64));
    signal.throwIfAborted();
  }
  return { slides, title, description, media };
}
