import { expect, test, vi } from 'vitest';
import { reserveSectionStage, uploadSectionStage } from '@/services/audio-studio';
import { createSectionAudioStorage, type StageIntent } from '../sectionAudioPersistence';

vi.mock('@/services/audio-studio', () => ({
  reserveSectionStage: vi.fn(),
  uploadSectionStage: vi.fn(),
}));

test('reserves a new derived stage if its original stage had to be replaced', async () => {
  const prior = {
    request_key: 'initial-derived-stage', byte_length: 44, sha256: 'f'.repeat(64),
    derived_from: { stage_id: 'expired-original-stage' },
  };
  const intent: StageIntent = { reservation: prior };
  vi.mocked(reserveSectionStage).mockResolvedValueOnce({
    stage_id: 'new-derived-stage', status: 'reserved', expires_at: '', wav_info: null,
  });
  vi.mocked(uploadSectionStage).mockResolvedValueOnce({
    stage_id: 'new-derived-stage', status: 'uploaded', expires_at: '', wav_info: null,
  });
  const result = await createSectionAudioStorage('project', 'section', 'owner', {}).stage(
    intent, async () => new ArrayBuffer(44), { stage_id: 'new-original-stage' },
  );
  expect(result).toBe('new-derived-stage');
  const used = vi.mocked(reserveSectionStage).mock.calls[0][2];
  expect(used.derived_from).toEqual({ stage_id: 'new-original-stage' });
  expect(used.request_key).not.toBe(prior.request_key);
});
