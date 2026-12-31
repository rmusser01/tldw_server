"""api/v1/schemas re-exports the models core owns (TASK-13950.15).

Core must not import api/v1/schemas (tests/lint/test_layering_contract.py), so the models core
reads are defined in core and re-exported here, as api/v1/schemas/history_selection_schemas.py
does. A row names an api module, the core module that defines the names, and every name that
moved. The re-export must be the same object, so FastAPI, isinstance checks and the OpenAPI
components see one definition.
"""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

API = "tldw_Server_API.app.api.v1.schemas"
CORE = "tldw_Server_API.app.core"
REPO_ROOT = Path(__file__).resolve().parents[3]

# (module under API, module under CORE, the names that moved). Slices append rows in order.
CORE_OWNED: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("evaluation_schemas_unified", "Evaluations.run_state", ("RunStatus",)),
    ("evaluation_recipe_schemas", "Evaluations.evaluation_recipe_schemas", ("ConfidenceSummary", "RecipeManifest", "RecipeRunRecord", "RecommendationSlot", "ReviewState")),
    ("embeddings_abtest_schemas", "DB_Management.embeddings_abtest_schemas", ("ABTestArm", "ABTestChunking", "ABTestCleanupPolicy", "ABTestLimits", "ABTestQuery", "ABTestReRanker", "ABTestRetrieval", "EmbeddingsABTestConfig")),
    ("synthetic_eval_schemas", "DB_Management.synthetic_eval_schemas", ("SyntheticEvalDraftSampleCreate", "SyntheticEvalPromotionCreate", "SyntheticEvalProvenance", "SyntheticEvalReviewActionCreate", "SyntheticEvalReviewActionType", "SyntheticEvalReviewState")),
    ("rag_schemas_unified", "RAG.rag_schemas_unified", ("KnowledgeSourceEmbeddingStatus", "KnowledgeSourceHealthEntry", "KnowledgeSourceHealthResponse", "KnowledgeSourceIndexStatus", "UnifiedBatchRequest", "UnifiedRAGRequest", "UnifiedRAGResponse")),
    ("_compat", "Utils.pydantic_compat", ("Field",)),
    ("audio_schemas", "TTS.speech_schemas", ("NormalizationOptions", "OpenAISpeechRequest")),
    ("audio_schemas", "Streaming.speech_chat_schemas", ("SpeechChatLLMConfig", "SpeechChatRequest", "SpeechChatResponse", "SpeechChatSTTConfig", "SpeechChatTTSConfig", "SpeechChatTiming", "SpeechChatTokenUsage")),
    ("research_workspace_capabilities", "Research_Workspace.research_workspace_capabilities", ("ResearchWorkspaceCapabilitiesResponse", "ResearchWorkspaceCapability", "ResearchWorkspaceCapabilityId", "ResearchWorkspaceCapabilityMode", "ResearchWorkspaceCapabilityStatus", "ResearchWorkspaceOverallStatus")),
    ("research_workspace_outputs", "Research_Workspace.research_workspace_outputs", ("ResearchWorkspaceOutputArtifactType", "ResearchWorkspaceOutputSettings", "ResearchWorkspaceOutputStatus", "ResearchWorkspaceOutputStatusResponse", "ResearchWorkspaceOutputSubmitRequest", "ResearchWorkspaceOutputSubmitResponse")),
    ("workspace_schemas", "Workspaces.workspace_schemas", ("WorkspaceArtifactRedaction", "WorkspaceArtifactResponse", "WorkspaceArtifactReviewState", "WorkspaceAssistantDefaultDegradedReason", "WorkspaceAssistantDefaults", "WorkspaceAssistantKind", "WorkspaceEffectiveAssistantDefault", "WorkspaceEffectiveAssistantDefaultSource", "WorkspaceEffectiveAssistantDefaultStatus", "WorkspaceOperationBase", "WorkspaceOperationStatus", "WorkspacePersonaMemoryMode")),
    ("chat_session_schemas", "Workspaces.chat_session_schemas", ("ALLOWED_ASSISTANT_KINDS", "ALLOWED_PERSONA_MEMORY_MODES", "ChatSessionCreate")),
    ("shared_workspace_recipient_schemas", "Sharing.shared_workspace_recipient_schemas", ("CloneWarningCode", "SharedWorkspaceCloneCounts", "SharedWorkspaceCloneError", "SharedWorkspaceCloneOperationResponse", "SharedWorkspaceCloneProgress", "SharedWorkspaceCloneReadiness", "SharedWorkspaceCloneResult", "SharedWorkspaceCloneWarning", "ShortCode", "_RecipientModel")),
    ("vn_asset_schemas", "VN_Assets.vn_asset_schemas", ("ReviewStatus", "SlotStatus", "VALID_REVIEW_STATUSES", "VNAssetBulkReviewRequest", "VNAssetCleanupRequest", "VNAssetCleanupResponse", "VNAssetGenerationPreflightResponse", "VNAssetGenerationRequest", "VNAssetGenerationStatusResponse", "VNAssetItemResponse", "VNAssetManifestResponse", "VNAssetPackCreate", "VNAssetPackResponse", "VNAssetPackUpdate", "VNAssetPromptPreviewRequest", "VNAssetPromptPreviewResponse", "VNAssetReadinessResponse", "VNAssetReviewRequest", "VNAssetSlotCreate", "VNAssetSlotPreflight", "VNAssetSlotResponse", "VNAssetSlotUpdate")),
    ("vn_play_schemas", "VN_Play.vn_play_schemas", ("VNPlayMode", "VNPlaySetupAssetPackOption", "VNPlaySetupCharacterOption", "VNPlaySetupCompatibility", "VNPlaySetupCompatibilityStatus", "VNPlaySetupDefaults", "VNPlaySetupEmptyState", "VNPlaySetupEmptyStateScope", "VNPlaySetupOptionsResponse", "VNPlaySetupPagination", "VNPlaySetupPaginationSet", "VNPlaySetupScriptVersionOption", "VNPlaySetupTrustLevel", "VNPlaySetupTrustSource", "VNPlaySetupWarning", "VNPlaySetupWarningSeverity", "VNPlaySetupWarningSummary")),
    ("flashcards", "Flashcards.flashcard_schemas", ("FlashcardCardType", "FlashcardGenerateRequest", "FlashcardGenerationType", "FlashcardPlanItem")),
    ("study_packs", "StudyPacks.study_pack_schemas", ("StudyPackCreateJobRequest", "StudyPackSourceSelection", "StudyPackSourceType")),
    ("document_upload_processing", "Ingestion_Media_Processing.document_upload_processing", ("DocumentModeCapability", "DocumentProcessingMode", "DocumentProcessingStatus", "DocumentUploadPreflightFile", "DocumentUploadPreflightItem")),
    ("media_request_models", "Ingestion_Media_Processing.media_request_models", ("AddMediaForm", "AudioVideoOptions", "AutoChunkingGoal", "ChunkMethod", "ChunkingMode", "ChunkingOptions", "MediaType", "OcrMode", "PdfEngine", "PdfOptions")),
    ("claims_schemas", "Claims_Extraction.claims_schemas", ("FVAAdjudicationResult", "FVAClaimFailure", "FVAClaimResult", "FVAEvidenceItem")),
    ("audiobook_schemas", "Audiobooks.audiobook_schemas", ("AlignmentEngine", "AlignmentPayload", "AlignmentWord", "ChapterPreview", "SubtitleFormat", "SubtitleMode", "SubtitleVariant")),
    ("llamacpp_admin_schemas", "Local_LLM.llamacpp_admin_schemas", ("LlamaCppAcquisitionJobListResponse", "LlamaCppAcquisitionJobResponse", "LlamaCppAsset", "LlamaCppAssetDownloadRequest", "LlamaCppAssetImportPreviewResponse", "LlamaCppAssetMetadata", "LlamaCppAssetsResponse", "LlamaCppInventoryItem", "LlamaCppInventoryResponse", "LlamaCppModelMetadata")),
    ("buddies", "Buddy.buddy_schemas", ("BuddyCreate", "BuddyModel", "BuddyName", "PersonaPackSource", "ResourceId", "StarterSource")),
    ("buddy_turns", "Buddy.buddy_schemas", ("BuddyTurnCreate",)),
    ("archetype_schemas", "Persona.archetype_schemas", ("ArchetypeBuddyDefaults", "ArchetypeMCPConfig", "ArchetypePersonaDefaults", "ArchetypePolicyDefaults", "ArchetypeStarterCommand", "ArchetypeSummary", "ArchetypeTemplate", "ArchetypeToolOverride")),
    ("persona", "Persona.archetype_schemas", ("PersonaConfirmationMode",)),
    ("research_runs_schemas", "Research.research_runs_schemas", ("ResearchArtifactManifestEntry", "ResearchCheckpointSummary", "ResearchRunResponse", "ResearchRunSnapshotResponse")),
    ("setup_schemas", "Setup.setup_schemas", ("SetupProviderCatalogEntry", "SetupProviderCatalogResponse", "SetupProviderType", "SetupProviderValidationResponse")),
    ("monitoring_schemas", "Monitoring.monitoring_schemas", ("Watchlist", "WatchlistRule")),
    ("file_artifacts_schemas", "File_Artifacts.file_artifacts_schemas", ("AsyncMode", "ExportFormat", "ExportMode", "FileArtifact", "FileCreateOptions", "FileCreateRequest", "FileExportInfo", "FileExportRequest", "FileType", "FileValidationIssue", "FileValidationResult")),
    ("chat_loop_schemas", "Chat.chat_loop_schemas", ("ChatLoopEvent", "ChatLoopEventType")),
    ("chat_request_schemas", "Chat.chat_request_schemas", ("_SERVER_MANAGED_CHAT_REQUEST_FIELDS", "_SERVER_MANAGED_CHAT_REQUEST_COMPACT_FIELDS", "_is_server_managed_chat_request_field", "MAX_PARAMETER_DEPTH", "MAX_PARAMETER_SIZE_BYTES", "_calculate_json_depth", "_validate_json_schema_structure", "FunctionDefinition", "ToolDefinition", "GeminiNativeToolDefinition", "ToolChoiceFunction", "ToolChoiceOption", "MAX_MESSAGE_CONTENT_LENGTH", "MAX_MESSAGE_NAME_LENGTH", "ChatCompletionRequestMessageContentPartText", "ChatCompletionRequestMessageContentPartImageURL", "ChatCompletionRequestMessageContentPartImage", "ChatCompletionRequestMessageContentPart", "BaseMessage", "ChatCompletionSystemMessageParam", "ChatCompletionUserMessageParam", "MAX_FUNCTION_ARGUMENTS_SIZE", "FunctionCall", "ToolCallFunctionPayload", "MAX_TOOL_CALL_ID_LENGTH", "ChatCompletionMessageToolCallParam", "ChatCompletionAssistantMessageParam", "ChatCompletionToolMessageParam", "ChatCompletionMessageParam", "ResponseFormatJsonSchemaSpec", "ResponseFormat", "TLDWContinuationSpec", "ResearchChatContextOutlineSection", "ResearchChatContextClaim", "ResearchChatContextVerificationSummary", "ResearchChatContextSourceTrustSummary", "ResearchChatContext", "ChatCompletionRequest")),
)


@pytest.mark.parametrize(("api_module", "core_module", "names"), CORE_OWNED, ids=[f"{a}->{c}" for a, c, _ in CORE_OWNED])
def test_api_schema_module_re_exports_the_core_owned_definition(
    api_module: str, core_module: str, names: tuple[str, ...]
) -> None:
    api = importlib.import_module(f"{API}.{api_module}")
    core = importlib.import_module(f"{CORE}.{core_module}")
    for name in names:
        assert getattr(api, name) is getattr(core, name), f"{API}.{api_module}.{name} is not {core.__name__}.{name}"
        obj = getattr(core, name)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            assert obj.__module__ == core.__name__, f"{name} is defined in {obj.__module__}"


def _db_management_modules_loaded_by(*mods: str) -> set[str]:
    code = "import importlib, sys\n" + "".join(f"importlib.import_module('{CORE}.{m}')\n" for m in mods)
    code += "print('\\n'.join(sorted(sys.modules)))"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    run = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return {m for m in run.stdout.split() if ".core.DB_Management" in m}


def test_the_evaluations_models_load_no_db_management_code() -> None:
    """Evaluations_DB imports these at module level, so they must stay model-only (S1). The two schema
    modules it also needs moved into DB_Management (TASK-13950.231) and may load only themselves."""
    assert _db_management_modules_loaded_by("Evaluations.run_state", "Evaluations.evaluation_recipe_schemas") == set()
    moved = ("embeddings_abtest_schemas", "synthetic_eval_schemas")
    assert _db_management_modules_loaded_by(*(f"DB_Management.{m}" for m in moved)) == {
        f"{CORE}.DB_Management",
        *(f"{CORE}.DB_Management.{m}" for m in moved),
    }
