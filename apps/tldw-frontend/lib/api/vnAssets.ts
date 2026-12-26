import { apiClient } from '@web/lib/api';
import type { ApiRequestConfig } from '@web/types/common';
import type {
  VNAssetBulkReviewRequest,
  VNAssetGenerationRequest,
  VNAssetGenerationPreflight,
  VNAssetGenerationStatus,
  VNAssetItem,
  VNAssetManifest,
  VNAssetOperations,
  VNAssetPack,
  VNAssetPackCreate,
  VNAssetPackUpdate,
  VNAssetPromptPreview,
  VNAssetPromptPreviewRequest,
  VNAssetReadiness,
  VNAssetReviewRequest,
  VNAssetSlot,
  VNAssetSlotUpdate,
  VNAssetStarterMatricesResponse,
  VNPackExportRequest,
  VNPackExportResponse,
  VNPackImportCommitRequest,
  VNPackImportCommitStartResponse,
  VNPackImportJob,
  VNPackImportPreview,
  VNPackImportPreviewStartResponse,
  VNPackPortabilityJob,
} from '@web/types/vn-assets';

const VN_ASSETS_BASE = '/vn/vn-assets';

export function listVNAssetPacks(config?: ApiRequestConfig): Promise<VNAssetPack[]> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs`, config);
}

export function createVNAssetPack(request: VNAssetPackCreate): Promise<VNAssetPack> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs`, request);
}

export function getVNAssetPack(packId: number): Promise<VNAssetPack> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}`);
}

export function updateVNAssetPack(packId: number, request: VNAssetPackUpdate): Promise<VNAssetPack> {
  return apiClient.patch(`${VN_ASSETS_BASE}/packs/${packId}`, request);
}

export function deleteVNAssetPack(packId: number): Promise<void> {
  return apiClient.delete(`${VN_ASSETS_BASE}/packs/${packId}`);
}

export function getStarterMatrices(): Promise<VNAssetStarterMatricesResponse> {
  return apiClient.get(`${VN_ASSETS_BASE}/starter-matrices`);
}

export function applyVNAssetMatrix(
  packId: number,
  matrixKey: string,
  overrides: Record<string, unknown> = {}
): Promise<VNAssetSlot[]> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/matrix/apply`, {
    matrix_key: matrixKey,
    overrides,
  });
}

export function listVNAssetSlots(packId: number): Promise<VNAssetSlot[]> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/slots`);
}

export function updateVNAssetSlot(
  packId: number,
  slotId: number,
  request: VNAssetSlotUpdate
): Promise<VNAssetSlot> {
  return apiClient.patch(`${VN_ASSETS_BASE}/packs/${packId}/slots/${slotId}`, request);
}

export function startVNAssetGeneration(
  packId: number,
  request: VNAssetGenerationRequest = {}
): Promise<VNAssetGenerationStatus> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/generate`, request);
}

export function getVNAssetGeneration(packId: number): Promise<VNAssetGenerationStatus> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/generation`);
}

export function getVNAssetGenerationPreflight(packId: number): Promise<VNAssetGenerationPreflight> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/generation/preflight`);
}

export function retryVNAssetSlot(
  packId: number,
  slotId: number,
  request: VNAssetGenerationRequest
): Promise<VNAssetGenerationStatus> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/slots/${slotId}/retry`, request);
}

export function cancelVNAssetGeneration(packId: number): Promise<VNAssetGenerationStatus> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/generation/cancel`);
}

export function listVNAssetItems(packId: number): Promise<VNAssetItem[]> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/items`);
}

export function getVNAssetItemPreview(packId: number, itemId: number, config?: ApiRequestConfig): Promise<Blob> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/items/${itemId}/preview`, { ...config, responseType: 'blob' });
}

export function uploadVNDerivedAsset(
  packId: number,
  source: VNAssetItem,
  image: Blob,
  requestKey: string,
  config: ApiRequestConfig,
  depthSlotId?: number,
): Promise<VNAssetItem> {
  const form = new FormData();
  form.set('slot_id', String(depthSlotId ?? source.slot_id));
  form.set('variant_index', String(depthSlotId ? 0 : source.variant_index));
  form.set('idempotency_key', requestKey);
  if (depthSlotId) form.set('parent_item_id', String(source.id));
  else form.set('sprite_cutout', 'true');
  form.set('file', image, depthSlotId ? 'depth' : 'sprite');
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/items/upload`, form, config);
}

export function reviewVNAssetItem(
  packId: number,
  itemId: number,
  request: VNAssetReviewRequest
): Promise<VNAssetItem> {
  return apiClient.patch(`${VN_ASSETS_BASE}/packs/${packId}/items/${itemId}/review`, request);
}

export function bulkReviewVNAssetItems(
  packId: number,
  request: VNAssetBulkReviewRequest,
  config?: ApiRequestConfig,
): Promise<VNAssetItem[]> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/items/bulk-review`, request, config);
}

export function setPreferredVNAssetItem(packId: number, itemId: number, config?: ApiRequestConfig): Promise<VNAssetItem> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/items/${itemId}/preferred`, undefined, config);
}

export function getVNAssetReadiness(packId: number): Promise<VNAssetReadiness> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/readiness`);
}

export function getVNAssetManifest(packId: number): Promise<VNAssetManifest> {
  return apiClient.get(`${VN_ASSETS_BASE}/packs/${packId}/manifest`);
}

export function previewVNAssetPrompt(
  packId: number,
  request: VNAssetPromptPreviewRequest
): Promise<VNAssetPromptPreview> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/prompt-preview`, request);
}

export function exportVNAssetPack(
  packId: number,
  request: VNPackExportRequest,
  config?: ApiRequestConfig
): Promise<VNPackExportResponse> {
  return apiClient.post(`${VN_ASSETS_BASE}/packs/${packId}/export`, request, config);
}

export function getVNPackExportJob(jobId: string, config?: ApiRequestConfig): Promise<VNPackPortabilityJob> {
  return apiClient.get(`${VN_ASSETS_BASE}/portability/exports/${encodeURIComponent(jobId)}`, config);
}

export function downloadVNPackExport(jobId: string, config?: ApiRequestConfig): Promise<Blob> {
  return apiClient.get(`${VN_ASSETS_BASE}/portability/exports/${encodeURIComponent(jobId)}/download`, {
    ...config,
    responseType: 'blob',
  });
}

export function createVNPackImportPreview(
  archive: File,
  idempotencyKey: string,
  config?: ApiRequestConfig
): Promise<VNPackImportPreviewStartResponse> {
  const formData = new FormData();
  formData.append('archive', archive);
  formData.append('idempotency_key', idempotencyKey);
  return apiClient.post(`${VN_ASSETS_BASE}/import/previews`, formData, config);
}

export function getVNPackImportPreview(previewId: number, config?: ApiRequestConfig): Promise<VNPackImportPreview> {
  return apiClient.get(`${VN_ASSETS_BASE}/import/previews/${previewId}`, config);
}

export function deleteVNPackImportPreview(previewId: number, config?: ApiRequestConfig): Promise<void> {
  return apiClient.delete(`${VN_ASSETS_BASE}/import/previews/${previewId}`, config);
}

export function commitVNPackImport(
  request: VNPackImportCommitRequest,
  config?: ApiRequestConfig
): Promise<VNPackImportCommitStartResponse> {
  return apiClient.post(`${VN_ASSETS_BASE}/import/commit`, request, config);
}

export function getVNPackImportJob(jobId: string, config?: ApiRequestConfig): Promise<VNPackImportJob> {
  return apiClient.get(`${VN_ASSETS_BASE}/portability/imports/${encodeURIComponent(jobId)}`, config);
}

export function getVNAssetOperations(config?: ApiRequestConfig): Promise<VNAssetOperations> {
  return apiClient.get(`${VN_ASSETS_BASE}/operations`, config);
}
