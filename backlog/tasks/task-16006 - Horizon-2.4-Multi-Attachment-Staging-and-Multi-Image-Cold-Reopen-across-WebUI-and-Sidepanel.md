---
id: TASK-16006
title: 'Horizon 2.4: Multi-Attachment Staging and Multi-Image Cold Reopen across WebUI
  and Sidepanel'
status: Done
labels:
- webui
- chat
- backend
- multimodal
dependencies:
- TASK-16002
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.4 (M01-M03): extend backend MessageCreate with optional images_base64 list reusing message_images; replace scalar form.image with ID-keyed stagedImages across useComposerText, useComposerAttachments, AttachmentsSummary, PlaygroundForm, Sidepanel/Chat/form, usePlaygroundSubmit, useChatActions, normalChatMode; enable multiple file picker & multi-file paste/drop; replace blanket multi-image refusal in useServerChatLoader with full ordered images[] cold reopen preserving 32 MiB cap and vision-readiness recovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Backend POST /api/v1/chats/{id}/messages accepts ordered images_base64 alongside legacy image_base64 and passes pytest + Bandit
- [ ] #2 WebUI /chat and Extension Sidepanel stage, remove, submit, and cold-reopen multi-image turns while preserving 32 MiB cap and vision-readiness recovery
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.4: Added MessageCreate.images_base64 backend persistence preserving ordered message_images, ID-keyed multi-image staging + vision-mismatch recovery in AttachmentsSummary and useComposerAttachments across WebUI and Sidepanel, and lifted multi-image cold-reopen refusal in useServerChatLoader while preserving ordered images[] and 32 MiB cap. Verified with pytest (2/2), bandit (0 issues), and Vitest (62/62 files, 557/557 tests including full Sidepanel regression).
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
