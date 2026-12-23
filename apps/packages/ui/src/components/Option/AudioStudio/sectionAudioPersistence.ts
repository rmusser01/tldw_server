import { sha256 } from '@noble/hashes/sha2.js';
import { bytesToHex } from '@noble/hashes/utils.js';
import {
  reserveSectionStage, uploadSectionStage,
  type readSectionEditor,
  type AudioStudioRequestOptions, type SectionAudioSource, type SectionEditorRead,
} from '@/services/audio-studio';
import { createAudioStudioIdempotencyKey } from './generationPayload';

export type StageIntent = { reservation?: Parameters<typeof reserveSectionStage>[2] };
export type SectionReceipt = NonNullable<Parameters<typeof readSectionEditor>[3]>;

export const responseStatus = (error: unknown) =>
  (error as { status?: number } | null)?.status;

export const responseDetail = (error: unknown) =>
  (error as { details?: { detail?: string } } | null)?.details?.detail;

export function sectionAudioError(error: unknown) {
  switch (responseDetail(error)) {
    case 'section_audio_staging_budget': return 'The server’s audio staging space is full. Try again after unused uploads expire.';
    case 'section_audio_stage_expired': return 'The audio upload expired. Retry to prepare it again.';
    case 'section_audio_stage_busy': return 'The server is still processing this upload. Try again shortly.';
    case 'section_audio_invalid_trim': return 'A clip extends past its source. Trim the clip and save again.';
    case 'section_audio_timeline_limit': return 'Section audio is limited to five minutes.';
    case 'section_audio_byte_limit': return 'Each WAV must be 64 MiB or smaller.';
    case 'section_audio_decoded_byte_limit': return 'The combined decoded audio exceeds the editor limit. Use shorter sources.';
    case 'section_audio_unsupported_wav': return 'Use a mono or stereo 16- or 24-bit PCM WAV.';
    default:
      if (responseStatus(error) === 404) return 'Audio is unavailable. Reload the project and try again.';
      if (responseStatus(error) === 413) return 'The audio exceeds the file or storage limit.';
      return error instanceof Error ? error.message : 'The audio request failed. Try again.';
  }
}

export function createSectionAudioStorage(
  projectId: string,
  sectionId: string,
  ownerKey: string,
  options: AudioStudioRequestOptions,
) {
  const storageKey = `tldw:audio-studio:section:${JSON.stringify([ownerKey, projectId, sectionId])}`;
  return {
    trackReceipt(receipt: SectionReceipt) {
      options.assertCurrent?.();
      try {
        sessionStorage.setItem(storageKey, JSON.stringify(receipt));
      } catch {
        throw new Error('Tab storage is unavailable. Enable it to save or render audio safely.');
      }
    },
    readReceipt(): SectionReceipt | undefined {
      try {
        const receipt = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null') as SectionReceipt | null;
        if (receipt && (receipt.operation === 'save_edit' || receipt.operation === 'publish_mix') &&
          typeof receipt.requestKey === 'string' && receipt.requestKey.length >= 16 && receipt.requestKey.length <= 200)
          return receipt;
      } catch {
        // The saved server head remains readable if tab storage is unavailable.
      }
    },
    clearReceipt() {
      options.assertCurrent?.();
      try {
        sessionStorage.removeItem(storageKey);
      } catch {
        // A retained identifier can be checked again on the next open.
      }
    },
    async stage(intent: StageIntent, readWav: () => Promise<ArrayBuffer>, origin?: SectionAudioSource) {
      let bytes: ArrayBuffer | undefined;
      const previousOrigin = intent.reservation?.derived_from;
      // A previous lineage stage can still resolve a promoted artifact, but cannot follow a replacement stage.
      if (previousOrigin?.stage_id && origin?.stage_id && previousOrigin.stage_id !== origin.stage_id)
        intent.reservation = undefined;
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          if (!intent.reservation) {
            bytes ??= await readWav();
            options.assertCurrent?.();
            intent.reservation = {
              request_key: createAudioStudioIdempotencyKey('wav', projectId),
              byte_length: bytes.byteLength,
              sha256: bytesToHex(sha256(new Uint8Array(bytes))),
              ...(origin ? { derived_from: origin } : {}),
            };
          }
          const stage = await reserveSectionStage(projectId, sectionId, intent.reservation, options);
          options.assertCurrent?.();
          if (stage.status !== 'reserved') return stage.stage_id;
          bytes ??= await readWav();
          options.assertCurrent?.();
          const uploaded = await uploadSectionStage(projectId, sectionId, stage.stage_id, bytes, options);
          options.assertCurrent?.();
          if (uploaded.status === 'reserved') throw new Error('Audio upload confirmation is pending. Retry to check it.');
          return uploaded.stage_id;
        } catch (error) {
          if (responseStatus(error) !== 410 || attempt === 1) throw error;
          intent.reservation = undefined;
        }
      }
      throw new Error('The upload expired. Try again.');
    },
  };
}

export function getSectionReceipt(head: SectionEditorRead, receipt: SectionReceipt) {
  if (head.receipt?.operation === receipt.operation && head.receipt.request_key === receipt.requestKey)
    return head.receipt.result;
}
