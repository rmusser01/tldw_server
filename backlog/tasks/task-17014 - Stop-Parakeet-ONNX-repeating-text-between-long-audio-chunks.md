---
id: TASK-17014
title: Stop Parakeet ONNX repeating text between long-audio chunks
status: Done
labels:
- stt
- audio
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Recordings longer than nemo_chunk_duration (120 s by default) are cut into overlapping chunks, and the default middle merge removes only half of the overlap, from the start of each chunk, by character proportion. Driving transcribe_with_parakeet_onnx with an error-free fake recogniser on 60 minutes of evenly paced speech returned 765 repeated words and 34 words cut mid-word out of 10,800. This is the default route on Linux and Windows, so saved transcripts, summaries and search are affected without any error. ADR required: no. Reason: corrects chunk boundaries inside one provider module; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A recording longer than the chunk duration returns every spoken word exactly once when the recogniser itself makes no mistakes, on both the TDT bundle and the single-graph path
- [x] #2 Chunks cover the whole recording with no gap or repeat and never exceed the configured chunk duration, including audio without any pause
- [x] #3 The nemo_overlap_duration setting is documented as the window searched for a pause on the ONNX route
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Approach: the default 'middle' route no longer overlaps chunks. Each chunk ends at the centre of the quietest 300 ms in its last nemo_overlap_duration seconds and the next starts there, so nothing is transcribed twice and no text has to be guessed away. One planner (_chunk_spans) serves the TDT bundle and single-graph paths. The explicit 'overlap' and 'simple' modes have no production caller and keep their behaviour.
test_upstream_bundle_chunking_respects_middle_merge pinned the defect (it expected recognised letters to be trimmed). It is renamed and now asserts that all chunk text is kept and every sample is transcribed once.
Verification: real Parakeet TDT v3 ONNX on 378 s of synthesised speech with a known script gave 21 surplus words before and 0 after, with no word lost at any of the three joins. Parakeet ONNX tests, ruff and mypy ratchets, static lint suite and Bandit pass. In the wider 28-file parallel run 12 Persona Whisper tests failed from the cross-test pollution recorded in TASK-13950.78; both files pass alone.
Limits: one synthetic voice, no music or noisy recording. Audio with no pause inside the search window can still be split mid-word, but is not repeated. Segment timestamps on this route are still estimated from text length and are unchanged.
Local review follow-up: (1) The last chunk now keeps at least the searched length, so a recording slightly longer than one chunk no longer ends in a sub-second chunk without context; the search is capped at a quarter of a chunk. (2) On single-graph exports that take mel features, features are computed from the real audio and padded afterwards, because ending chunks early had put silence into nearly every chunk's normalisation. Two input-preparation tests expected features of the silence-padded audio and now expect features of the real audio. (3) On five 120.2 s clips the real v3 model no longer invents or shortens the final words, though one clip has a new misheard word earlier in its last chunk. No real mel-feature export was available, so that path is covered by tests and by a feature comparison with librosa 0.11.
Second review follow-up: (1) The split point is now the quiet 30 ms nearest the centre of the quietest 300 ms. Before, a pause shorter than about 150 ms could be missed and a word next to it cut; error-free fake speech whose longest pause is 50 to 140 ms now returns every word once. On the synthesised recording the cuts moved by at most 14 ms, inside the same pauses, so the real-model run was not repeated. (2) A property test pins that chunks cover the audio once and never exceed the chunk length. Limit: with background noise that swings widely inside a pause, the split can move to a quieter spot up to about 130 ms away, rarely inside a word (4 of 6,000 synthetic scenes got worse, 519 got better). Correction: the 'overlap' and 'simple' modes keep their chunk plan and merge, but on mel-feature exports their padded last chunk also gets the features described above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Long Parakeet ONNX transcripts no longer repeat text or cut words at chunk joins. Chunks now meet at pauses instead of overlapping.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
