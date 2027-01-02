import React, { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Archive, ClipboardList, Images, LayoutGrid, Settings, RefreshCw, RotateCcw, Trash2 } from 'lucide-react';
import { ApiError, buildAuthHeaders } from '@web/lib/api';
import {
  clearPendingVNAssetGeneration,
  createVNAssetIdempotencyKey,
  readPendingVNAssetGeneration,
  type PendingVNAssetGeneration,
} from '@web/lib/vnAssetIdempotency';
import { useVNGenerationRecovery } from '@web/hooks/useVNGenerationRecovery';
import type { ApiRequestConfig } from '@web/types/common';
import { readVNCommands, sameVNCommandScope, type VNCommandScope } from '@web/lib/vnGenerationRecovery';
import { isVNGenerationRejected } from '@web/lib/api/vnGenerationErrors';
import { Badge } from '@web/components/ui/Badge';
import { Button } from '@web/components/ui/Button';
import GenerationMonitor from '@web/components/vn-assets/GenerationMonitor';
import MatrixEditor from '@web/components/vn-assets/MatrixEditor';
import OperationsPanel from '@web/components/vn-assets/OperationsPanel';
import PackList from '@web/components/vn-assets/PackList';
import PackSetup from '@web/components/vn-assets/PackSetup';
import PortabilityPanel from '@web/components/vn-assets/PortabilityPanel';
import ReadinessPanel from '@web/components/vn-assets/ReadinessPanel';
import ReviewBoard from '@web/components/vn-assets/ReviewBoard';
import {
  applyVNAssetMatrix,
  bulkReviewVNAssetItems,
  uploadVNDerivedAsset,
  cancelVNAssetGeneration,
  createVNAssetPack,
  getStarterMatrices,
  getVNAssetGeneration,
  getVNAssetGenerationPreflight,
  getVNAssetItemPreview,
  getVNAssetReadiness,
  listVNAssetItems,
  listVNAssetPacks,
  listVNAssetSlots,
  setPreferredVNAssetItem,
  startVNAssetGeneration,
  retryVNAssetSlot,
} from '@web/lib/api/vnAssets';
import type {
  VNAssetBulkReviewRequest,
  VNAssetGenerationStatus,
  VNAssetGenerationPreflight,
  VNAssetItem,
  VNAssetPack,
  VNAssetReadiness,
  VNAssetSlot,
  VNAssetStarterMatrix,
} from '@web/types/vn-assets';

const REVIEW_REFRESH_ERROR = 'Review saved. Refresh pack details to update readiness.';

const workflowSteps = [
  { key: 'setup', label: 'Setup', icon: Settings },
  { key: 'matrix', label: 'Matrix', icon: LayoutGrid },
  { key: 'generation', label: 'Generation', icon: Images },
  { key: 'review', label: 'Review', icon: ClipboardList },
  { key: 'portability', label: 'Portability', icon: Archive },
] as const;

function plannedAssetLabel(count: number): string {
  return `${count} planned ${count === 1 ? 'asset' : 'assets'}`;
}

function isMissingGenerationResource(error: unknown): boolean {
  if (!(error instanceof ApiError) || error.status !== 404) return false
  // Canonical ApiError.detail is unknown (TASK-13526 stage 2); the VN
  // rejection envelopes carry the code as a string detail.
  const detail = typeof error.detail === 'string' ? error.detail : ''
  return ['slot_not_found', 'pack_not_found'].includes(detail || error.message)
}

function legacyOperation(scope: VNCommandScope, packId: number): string {
  return JSON.stringify([scope.server, scope.principal, packId]);
}

function selectedPackStorageKey(scope: VNCommandScope): string {
  return `vn-assets:selected-pack:v2:${encodeURIComponent(scope.server)}:${encodeURIComponent(scope.principal)}`;
}

function readSelectedPackId(scope: VNCommandScope): number | null {
  const key = selectedPackStorageKey(scope);
  if (typeof window === 'undefined') return null;
  try {
    const id = Number(window.sessionStorage.getItem(key));
    return Number.isSafeInteger(id) && id > 0 ? id : null;
  } catch {
    return null;
  }
}

export default function VNAssetsWorkbench() {
  const [packs, setPacks] = useState<VNAssetPack[]>([]);
  const [selectedPack, setSelectedPack] = useState<VNAssetPack | null>(null);
  const [starterMatrices, setStarterMatrices] = useState<VNAssetStarterMatrix[]>([]);
  const [slots, setSlots] = useState<VNAssetSlot[]>([]);
  const [reviewSnapshot, setReviewSnapshot] = useState<{ packKey: string; items: VNAssetItem[] } | null>(null);
  const [generation, setGeneration] = useState<VNAssetGenerationStatus | null>(null);
  const [preflight, setPreflight] = useState<{
    packId: number;
    scope: VNCommandScope;
    result: VNAssetGenerationPreflight;
  } | null>(null);
  const [preflightError, setPreflightError] = useState<string | null>(null);
  const [preflightRevision, setPreflightRevision] = useState(0);
  const [loadedPackId, setLoadedPackId] = useState<number | null>(null);
  const reviewsInFlight = useRef(new Set<string>());
  const reviewVerification = useRef<Promise<boolean> | null>(null);
  const [reviewingPacks, setReviewingPacks] = useState<ReadonlySet<string>>(() => new Set());
  const generationCommandPending = useRef(new Map<number, symbol>());
  const [pendingCommands, setPendingCommands] = useState<Record<number, { kind: 'start' | 'retry' | 'cancel'; slotId?: number }>>({});
  const legacyReceipts = useRef(new Map<string, PendingVNAssetGeneration>());
  const autoReconciledKeys = useRef(new Set<string>());
  const selectedPackIdRef = useRef<number | null>(null);
  const refreshRevision = useRef(0);
  const refreshInFlight = useRef<{ packId: number; revision: number; promise: Promise<void> } | null>(null);
  selectedPackIdRef.current = selectedPack?.id ?? null;
  const [readiness, setReadiness] = useState<VNAssetReadiness | null>(null);
  const [activeWorkflowStep, setActiveWorkflowStep] = useState<(typeof workflowSteps)[number]['key']>('setup');
  const [isLoading, setIsLoading] = useState(true);
  const [isCreating, setIsCreating] = useState(false);
  const [isApplyingMatrix, setIsApplyingMatrix] = useState(false);
  const selectedCommand = selectedPack ? pendingCommands[selectedPack.id] : undefined;
  const isStartingGeneration = selectedCommand?.kind === 'start';
  const isCancellingGeneration = selectedCommand?.kind === 'cancel';
  const retryingSlotId = selectedCommand?.kind === 'retry' ? selectedCommand.slotId ?? null : null;
  const [error, setError] = useState<string | null>(null);
  const [title, setTitle] = useState('Untitled VN asset pack');
  const [primaryCharacterId, setPrimaryCharacterId] = useState('1');
  const [discardConfirmed, setDiscardConfirmed] = useState(false);
  const [accountRevision, setAccountRevision] = useState(0);
  const recovery = useVNGenerationRecovery(useCallback((resetAccount: boolean) => {
    setPreflight(null);
    setPreflightError(null);
    reviewVerification.current = null;
    if (resetAccount) {
      generationCommandPending.current.clear();
      setPendingCommands({});
      legacyReceipts.current.clear();
      autoReconciledKeys.current.clear();
    }
    setDiscardConfirmed(false);
    ++refreshRevision.current;
    if (resetAccount) {
      selectedPackIdRef.current = null;
      setSelectedPack(null);
      setPacks([]);
      setReviewSnapshot(null);
      setAccountRevision((value) => value + 1);
    }
  }, []));
  const { authority, captureCurrent, isAuthority, isCurrent, ready, verifiedRevision, verify } = recovery;
  const savedCommand = recovery.commands.find((command) => command.packId === selectedPack?.id);
  const currentPreflight = ready && preflight && preflight.packId === selectedPack?.id && isAuthority(preflight.scope)
    ? preflight.result
    : null;
  const generationActive = ['queued', 'enqueued', 'processing'].includes(generation?.status ?? '');
  const activeGenerationPack = useRef<number | null>(null);

  const starterMatrix = starterMatrices[0] ?? null;

  const finishGenerationCommand = useCallback((packId: number, token: symbol, notSent = false): void => {
    if (generationCommandPending.current.get(packId) !== token) return;
    if (notSent && selectedPackIdRef.current === packId) {
      setError('The request was not sent because verification was interrupted. Try again.');
    }
    generationCommandPending.current.delete(packId);
    setPendingCommands((previous) => {
      const next = { ...previous };
      delete next[packId];
      return next;
    });
  }, []);

  const readinessBadge = useMemo(() => {
    if (!readiness) return 'Setup';
    return readiness.ready ? 'Ready' : readiness.status;
  }, [readiness]);

  const refreshPackDetails = useCallback((pack: VNAssetPack, afterMutation = false): Promise<void> => {
    if (!authority || !isAuthority(authority) || selectedPackIdRef.current !== pack.id) return Promise.resolve();
    if (afterMutation) ++refreshRevision.current;
    const revision = refreshRevision.current;
    const pending = refreshInFlight.current;
    if (pending?.packId === pack.id && pending.revision === revision) return pending.promise;
    const isCurrent = () => isAuthority(authority) && selectedPackIdRef.current === pack.id && revision === refreshRevision.current;

    const load = async () => {
      try {
        if (afterMutation && pending?.packId === pack.id) await pending.promise;
        if (!isCurrent()) return;
        // Read status first so terminal batches cannot strand earlier item/slot snapshots.
        const nextGeneration = await getVNAssetGeneration(pack.id);
        if (!isCurrent()) return;
        const results = await Promise.allSettled([
          listVNAssetSlots(pack.id),
          listVNAssetItems(pack.id),
          getVNAssetReadiness(pack.id),
        ]);
        if (!isCurrent()) return;
        const [nextSlots, nextItems, nextReadiness] = results;
        // Let every request finish before another refresh, including on failure.
        if (nextSlots.status === 'rejected') throw nextSlots.reason;
        if (nextItems.status === 'rejected') throw nextItems.reason;
        if (nextReadiness.status === 'rejected') throw nextReadiness.reason;
        setSlots(nextSlots.value);
        setReviewSnapshot({ packKey: legacyOperation(authority, pack.id), items: nextItems.value });
        setGeneration(nextGeneration);
        setReadiness(nextReadiness.value);
        setLoadedPackId(pack.id);
        setError((previous) => previous === 'Could not refresh generation progress. Refresh to try again.' ||
          previous === 'Could not load generation status. Refresh to try again.' ||
          previous === REVIEW_REFRESH_ERROR ? null : previous);
      } catch (loadError) {
        if (isCurrent()) throw loadError;
      }
    };
    const promise = load().finally(() => {
      if (refreshInFlight.current?.promise === promise) refreshInFlight.current = null;
    });
    refreshInFlight.current = { packId: pack.id, revision, promise };
    return promise;
  }, [authority, isAuthority]);

  const reconcilePendingGeneration = useCallback(async (pack: VNAssetPack): Promise<boolean> => {
    // Key-only parent receipts remain separate from dev's complete, scoped requests.
    const original = recovery.captureCurrent();
    if (!original || original.scope.principal !== String(pack.owner_user_id)) return false;
    const operation = legacyOperation(original.scope, pack.id);
    const pending = readPendingVNAssetGeneration(original.scope, pack.id) ?? legacyReceipts.current.get(operation);
    if (!pending || !recovery.ready || recovery.commands.some((command) => command.packId === pack.id) ||
        generationCommandPending.current.has(pack.id)) return false;
    legacyReceipts.current.set(operation, pending);
    const token = Symbol('legacy-generation-command');
    generationCommandPending.current.set(pack.id, token);
    ++refreshRevision.current;
    setPendingCommands((previous) => ({
      ...previous,
      [pack.id]: { kind: pending.kind, slotId: pending.kind === 'retry' ? pending.slotId : undefined },
    }));
    const capture = await recovery.verify();
    if (!capture || !sameVNCommandScope(original.scope, capture.scope) || !recovery.isCurrent(capture) ||
        capture.scope.principal !== String(pack.owner_user_id)) {
      finishGenerationCommand(pack.id, token, !capture);
      return false;
    }
    const forget = () => {
      clearPendingVNAssetGeneration(capture.scope, pack.id, pending.key);
      if (legacyReceipts.current.get(operation)?.key === pending.key) legacyReceipts.current.delete(operation);
    };
    try {
      if (readVNCommands(capture.scope).some((command) => command.packId === pack.id)) return false;
      const request = { idempotency_key: pending.key };
      const recovered = pending.kind === 'start'
        ? await startVNAssetGeneration(pack.id, request)
        : await retryVNAssetSlot(pack.id, pending.slotId!, request);
      if (!recovery.isCurrent(capture)) return false;
      forget();
      if (selectedPackIdRef.current === pack.id) {
        setGeneration(recovered);
        setError(null);
      }
    } catch (recoveryError) {
      if (!recovery.isCurrent(capture)) return false;
      if (isMissingGenerationResource(recoveryError) || isVNGenerationRejected(recoveryError)) forget();
      if (selectedPackIdRef.current === pack.id) {
        setError(recoveryError instanceof Error ? recoveryError.message
          : `Could not reconcile the pending generation request (pack ${pack.id}, kind ${pending.kind}${pending.kind === 'retry' && typeof pending.slotId === 'number' && Number.isSafeInteger(pending.slotId) && pending.slotId > 0 ? `, slot ${pending.slotId}` : ''}).`);
      }
    } finally {
      finishGenerationCommand(pack.id, token);
    }
    return true;
  }, [finishGenerationCommand, recovery]);

  useEffect((): void => {
    if (!authority && recovery.error) setIsLoading(false);
  }, [authority, recovery.error]);

  useEffect(() => {
    if (!authority) return;
    let cancelled = false;
    const isCurrent = () => !cancelled && isAuthority(authority);

    async function loadInitialState() {
      setIsLoading(true);
      setError(null);
      try {
        const [nextPacks, matrices] = await Promise.all([
          listVNAssetPacks(),
          getStarterMatrices(),
        ]);
        if (!isCurrent()) return;
        setPacks(nextPacks);
        setStarterMatrices(matrices.matrices ?? []);
      } catch (loadError) {
        if (isCurrent()) {
          setError(loadError instanceof Error ? loadError.message : 'Failed to load VN asset packs');
        }
      } finally {
        if (isCurrent()) {
          setIsLoading(false);
        }
      }
    }

    void loadInitialState();
    return () => {
      cancelled = true;
    };
  }, [accountRevision, authority, isAuthority]);

  useEffect(() => {
    setError(null);
  }, [selectedPack?.id, accountRevision]);

  useEffect(() => {
    if (!authority || !isAuthority(authority) || selectedPack || !packs.length) return;
    const capture = captureCurrent();
    // Defer persisted selection until revalidation finishes without restarting the list.
    if (!capture && !recovery.unreadable) return;
    const selectedId = capture && sameVNCommandScope(authority, capture.scope) ? readSelectedPackId(capture.scope) : null;
    setSelectedPack(packs.find((pack) => pack.id === selectedId && String(pack.owner_user_id) === authority.principal) ?? packs[0]);
  }, [packs, selectedPack, authority, isAuthority, captureCurrent, recovery.ready, recovery.unreadable]);

  useEffect(() => {
    const capture = captureCurrent();
    if (!recovery.ready || !capture || !selectedPack || capture.scope.principal !== String(selectedPack.owner_user_id)) return;
    const key = selectedPackStorageKey(capture.scope);
    try {
      window.sessionStorage.setItem(key, String(selectedPack.id));
    } catch {
      // Pack selection still works when tab storage is unavailable.
    }
  }, [selectedPack, recovery.ready, captureCurrent]);

  useEffect(() => {
    setLoadedPackId(null);
    setGeneration(null);
    setSlots([]);
    setReadiness(null);
    const revision = ++refreshRevision.current;
    if (!selectedPack || !recovery.ready) {
      return;
    }

    let cancelled = false;
    async function loadPackDetails() {
      try {
        await refreshPackDetails(selectedPack);
      } catch {
        if (!cancelled && revision === refreshRevision.current) {
          setError('Could not load generation status. Refresh to try again.');
        }
      }
    }

    void loadPackDetails();
    return () => {
      cancelled = true;
    };
  }, [selectedPack, refreshPackDetails, recovery.ready, recovery.verifiedRevision]);

  useEffect(() => {
    if (!selectedPack || loadedPackId !== selectedPack.id || !recovery.ready) return;
    const original = recovery.captureCurrent();
    if (!original || original.scope.principal !== String(selectedPack.owner_user_id)) return;
    const operation = legacyOperation(original.scope, selectedPack.id);
    const pending = readPendingVNAssetGeneration(original.scope, selectedPack.id) ?? legacyReceipts.current.get(operation);
    if (!pending) return;
    const attempt = JSON.stringify([operation, pending.key]);
    if (autoReconciledKeys.current.has(attempt)) return;
    autoReconciledKeys.current.add(attempt);
    if (recovery.commands.some((command) => command.packId === selectedPack.id)) return;
    void (async () => {
      const reconciled = await reconcilePendingGeneration(selectedPack);
      if (reconciled && recovery.isCurrent(original) && selectedPackIdRef.current === selectedPack.id) {
        try {
          await refreshPackDetails(selectedPack, true);
        } catch {
          if (recovery.isCurrent(original)) setError('Could not refresh generation progress. Refresh to try again.');
        }
      }
    })();
  }, [selectedPack, loadedPackId, reconcilePendingGeneration, refreshPackDetails, recovery]);

  useEffect(() => {
    let cancelled = false;
    setPreflight(null);
    setPreflightError(null);
    if (!selectedPack || !ready) return;
    const capture = captureCurrent();
    if (!capture) return;
    const packId = selectedPack.id;
    const canAdopt = () => !cancelled && selectedPackIdRef.current === packId && isCurrent(capture);
    getVNAssetGenerationPreflight(packId).then((result) => {
      if (canAdopt()) setPreflight({ packId, scope: capture.scope, result });
    }).catch(() => {
      if (canAdopt()) setPreflightError('Generation configuration could not be checked. Refresh to try again.');
    });
    return () => { cancelled = true; };
  }, [selectedPack, captureCurrent, isCurrent, ready, verifiedRevision, preflightRevision]);

  useEffect(() => {
    if (!selectedPack || loadedPackId !== selectedPack.id) {
      activeGenerationPack.current = null;
    } else if (generationActive) {
      activeGenerationPack.current = selectedPack.id;
    } else if (activeGenerationPack.current === selectedPack.id) {
      activeGenerationPack.current = null;
      setPreflightRevision((revision) => revision + 1);
    }
  }, [selectedPack, loadedPackId, generationActive]);

  useEffect(() => {
    if (!selectedPack || loadedPackId !== selectedPack.id || !generationActive) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        if (!generationCommandPending.current.has(selectedPack.id)) await refreshPackDetails(selectedPack);
      } catch {
        if (!cancelled) setError('Could not refresh generation progress. Refresh to try again.');
      } finally {
        if (!cancelled) timer = setTimeout(poll, 3000);
      }
    };
    timer = setTimeout(poll, 3000);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [selectedPack, loadedPackId, generationActive, refreshPackDetails]);

  const handleRefreshGeneration = useCallback(async () => {
    if (!selectedPack || generationCommandPending.current.has(selectedPack.id)) return;
    const original = recovery.captureCurrent();
    if (!original) return;
    setPreflightRevision((revision) => revision + 1);
    setError(null);
    try {
      if (!savedCommand) {
        const pending = original.scope.principal === String(selectedPack.owner_user_id) && (
          readPendingVNAssetGeneration(original.scope, selectedPack.id) ??
          legacyReceipts.current.get(legacyOperation(original.scope, selectedPack.id))
        );
        if (pending && !await reconcilePendingGeneration(selectedPack)) return;
      }
      if (!recovery.isCurrent(original)) return;
      await refreshPackDetails(selectedPack);
    } catch {
      if (recovery.isCurrent(original) && selectedPackIdRef.current === selectedPack.id) {
        setError('Could not refresh generation progress. Refresh to try again.');
      }
    }
  }, [selectedPack, reconcilePendingGeneration, refreshPackDetails, savedCommand, recovery]);

  const handleCreatePack = useCallback(async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const parsedCharacterId = Number(primaryCharacterId);
    const guest = new FormData(event.currentTarget).get('guestCharacterId');
    const guestId = guest ? Number(guest) : null;
    if (guestId !== null && (!Number.isSafeInteger(guestId) || guestId <= 0 || guestId === parsedCharacterId)) {
      setError('Enter a different positive character ID for the guest.');
      return;
    }
    if (!title.trim() || !Number.isInteger(parsedCharacterId) || parsedCharacterId <= 0) {
      setError('Enter a pack title and a positive character ID.');
      return;
    }

    setIsCreating(true);
    setError(null);
    try {
      const created = await createVNAssetPack({
        title: title.trim(),
        primary_character_id: parsedCharacterId,
        ...(guestId === null ? {} : { cast: { lead: parsedCharacterId, guest: guestId } }),
        apply_starter_matrix: false,
      });
      setPacks((previous) => [created, ...previous.filter((pack) => pack.id !== created.id)]);
      setSelectedPack(created);
      setActiveWorkflowStep('matrix');
    } catch (createError) {
      setError(createError instanceof Error ? createError.message : 'Failed to create VN asset pack');
    } finally {
      setIsCreating(false);
    }
  }, [primaryCharacterId, title]);

  const handleApplyStarterMatrix = useCallback(async (matrixKey: string, overrides: Record<string, unknown>) => {
    if (!selectedPack || !starterMatrix) return;
    setIsApplyingMatrix(true);
    setError(null);
    try {
      const nextSlots = await applyVNAssetMatrix(selectedPack.id, matrixKey, overrides);
      const plannedOutputCount = nextSlots.reduce(
        (total, slot) => total + Math.max(0, slot.variant_count),
        0
      );
      setSlots(nextSlots);
      setSelectedPack((previous) =>
        previous && previous.id === selectedPack.id
          ? { ...previous, planned_output_count: plannedOutputCount }
          : previous
      );
      setPacks((previous) =>
        previous.map((pack) =>
          pack.id === selectedPack.id ? { ...pack, planned_output_count: plannedOutputCount } : pack
        )
      );
      setActiveWorkflowStep('generation');
    } catch (applyError) {
      setError(applyError instanceof Error ? applyError.message : 'Failed to apply starter matrix');
    } finally {
      setIsApplyingMatrix(false);
    }
  }, [selectedPack, starterMatrix]);

  const runGeneration = useCallback(async (slotId?: number, recover = false) => {
    if (!selectedPack || loadedPackId !== selectedPack.id || !recovery.ready ||
        generationCommandPending.current.has(selectedPack.id) || (savedCommand && !recover)) return;
    const original = recovery.captureCurrent();
    if (!original) return;
    const operation = legacyOperation(original.scope, selectedPack.id);
    const stored = original.scope.principal === String(selectedPack.owner_user_id) && (
      readPendingVNAssetGeneration(original.scope, selectedPack.id) ?? legacyReceipts.current.get(operation)
    );
    if (stored && !recover) {
      if (stored.kind !== (slotId === undefined ? 'start' : 'retry') ||
          (stored.kind === 'retry' && stored.slotId !== slotId)) {
        setError('Finish the previous generation request with Refresh before starting another.');
      } else {
        await reconcilePendingGeneration(selectedPack);
      }
      return;
    }
    const token = Symbol('generation-command');
    generationCommandPending.current.set(selectedPack.id, token);
    ++refreshRevision.current;
    const packId = selectedPack.id;
    const sourceBatchId = slotId === undefined ? null : generation?.failed_slot_batch_ids?.[slotId];
    const command = recover ? savedCommand : {
      packId, slotId,
      request: {
        idempotency_key: createVNAssetIdempotencyKey('vn-generation'),
        ...(slotId !== undefined && sourceBatchId != null ? { source_batch_id: sourceBatchId } : {}),
      },
    };
    if (!command) { finishGenerationCommand(packId, token); return; }
    setPendingCommands((previous) => ({ ...previous, [packId]: { kind: command.slotId === undefined ? 'start' : 'retry', slotId: command.slotId } }));
    setError(null);
    const capture = await recovery.verify();
    if (!capture || !sameVNCommandScope(original.scope, capture.scope) || !recovery.isCurrent(capture)) {
      finishGenerationCommand(packId, token, !capture);
      return;
    }
    if (!recover && capture.scope.principal === String(selectedPack.owner_user_id) && (
      readPendingVNAssetGeneration(capture.scope, packId) ?? legacyReceipts.current.get(operation)
    )) {
      if (selectedPackIdRef.current === packId) {
        setError('Finish the previous generation request with Refresh before starting another.');
      }
      finishGenerationCommand(packId, token);
      return;
    }
    if (!recovery.remember(capture, command)) {
      finishGenerationCommand(packId, token);
      return;
    }
    try {
      const nextGeneration = command.slotId === undefined
        ? await startVNAssetGeneration(packId, command.request)
        : await retryVNAssetSlot(packId, command.slotId, command.request);
      if (!recovery.isCurrent(capture)) return;
      recovery.forget(capture, command);
      if (selectedPackIdRef.current === packId) {
        setGeneration(nextGeneration);
        setActiveWorkflowStep('generation');
      }
    } catch (startError) {
      if (!recovery.isCurrent(capture)) return;
      if (!recover && isVNGenerationRejected(startError)) recovery.forget(capture, command);
      if (selectedPackIdRef.current === packId) {
        setError(startError instanceof Error ? startError.message : recover
          ? `Could not reconcile the pending generation request (pack ${packId}, kind ${command.slotId === undefined ? 'start' : 'retry'}${command.slotId === undefined ? '' : `, slot ${command.slotId}`}).`
          : 'Generation could not be started. Retry to check the same request.');
      }
    } finally {
      finishGenerationCommand(packId, token);
    }
  }, [selectedPack, loadedPackId, generation, finishGenerationCommand, recovery, savedCommand, reconcilePendingGeneration]);

  const handleCancelGeneration = useCallback(async () => {
    if (!selectedPack || !recovery.ready || savedCommand || generationCommandPending.current.has(selectedPack.id)) return;
    const packId = selectedPack.id;
    const original = recovery.captureCurrent();
    if (!original) return;
    const operation = legacyOperation(original.scope, packId);
    const pending = original.scope.principal === String(selectedPack.owner_user_id) && (
      readPendingVNAssetGeneration(original.scope, packId) ?? legacyReceipts.current.get(operation)
    );
    const token = Symbol('cancel-command');
    generationCommandPending.current.set(selectedPack.id, token);
    ++refreshRevision.current;
    setPendingCommands((previous) => ({ ...previous, [packId]: { kind: 'cancel' } }));
    setError(null);
    const capture = await recovery.verify();
    if (!capture || !sameVNCommandScope(original.scope, capture.scope) || !recovery.isCurrent(capture)) {
      finishGenerationCommand(selectedPack.id, token, !capture);
      return;
    }
    try {
      const nextGeneration = await cancelVNAssetGeneration(packId);
      if (!recovery.isCurrent(capture)) return;
      if (pending) clearPendingVNAssetGeneration(capture.scope, packId, pending.key);
      if (pending && legacyReceipts.current.get(operation)?.key === pending.key) legacyReceipts.current.delete(operation);
      if (selectedPackIdRef.current === packId) setGeneration(nextGeneration);
    } catch (cancelError) {
      if (!recovery.isCurrent(capture)) return;
      if (selectedPackIdRef.current === packId) {
        setError(cancelError instanceof Error ? cancelError.message : 'Failed to cancel generation');
      }
    } finally {
      finishGenerationCommand(packId, token);
    }
  }, [selectedPack, finishGenerationCommand, recovery, savedCommand]);

  const reviewKey = authority && selectedPack ? legacyOperation(authority, selectedPack.id) : null;
  const reviewAvailable = reviewKey !== null && reviewSnapshot?.packKey === reviewKey;
  const reviewBusy = reviewKey !== null && reviewingPacks.has(reviewKey);

  const captureReviewPack = useCallback(() => {
    if (!selectedPack || !authority || !reviewAvailable || authority.principal !== String(selectedPack.owner_user_id)) {
      throw new Error('This pack must finish loading before you can review items.');
    }
    return { pack: selectedPack, scope: authority };
  }, [authority, reviewAvailable, selectedPack]);

  const matchesReviewView = useCallback((scope: VNCommandScope, packId: number) => {
    const verified = captureCurrent();
    return selectedPackIdRef.current === packId && !!verified && sameVNCommandScope(verified.scope, scope);
  }, [captureCurrent]);

  const verifyReviewOwner = useCallback(() => {
    if (reviewVerification.current) return reviewVerification.current;
    const pending = verify().then(Boolean).finally(() => {
      if (reviewVerification.current === pending) reviewVerification.current = null;
    });
    reviewVerification.current = pending;
    return pending;
  }, [verify]);

  const saveReview = useCallback(async (
    submit: (packId: number, config: ApiRequestConfig) => Promise<(items: VNAssetItem[]) => VNAssetItem[]>,
    refreshPreflight = false,
  ): Promise<boolean> => {
    const { pack, scope } = captureReviewPack();
    const key = legacyOperation(scope, pack.id);
    if (reviewsInFlight.current.has(key)) return false;
    reviewsInFlight.current.add(key);
    setReviewingPacks(new Set(reviewsInFlight.current));
    const isSelected = () => matchesReviewView(scope, pack.id);
    try {
      if (!await verifyReviewOwner() || !isSelected()) return false;
      const applyReview = await submit(pack.id, { baseURL: scope.server, headers: buildAuthHeaders('POST') });
      if (selectedPackIdRef.current !== pack.id) return false;
      if (!captureCurrent()) await verifyReviewOwner();
      if (!isSelected()) return false;
      setReviewSnapshot((snapshot) => snapshot?.packKey === key
        ? { packKey: key, items: applyReview(snapshot.items) } : snapshot);
      if (refreshPreflight) setPreflightRevision((revision) => revision + 1);
      void refreshPackDetails(pack, true).catch(() => {
        if (isSelected()) setError(REVIEW_REFRESH_ERROR);
      });
      return true;
    } catch (reviewError) {
      if (!isSelected()) return false;
      throw reviewError;
    } finally {
      reviewsInFlight.current.delete(key);
      setReviewingPacks(new Set(reviewsInFlight.current));
    }
  }, [captureCurrent, captureReviewPack, matchesReviewView, refreshPackDetails, verifyReviewOwner]);

  const handleBulkReview = (request: VNAssetBulkReviewRequest) => saveReview(async (packId, config) => {
    const reviewedItems = await bulkReviewVNAssetItems(packId, request, config);
    const reviewedById = new Map(reviewedItems.map((item) => [item.id, item]));
    return (items) => items.map((item) => reviewedById.get(item.id) ?? item);
  }, true);

  const handleSetPreferred = (itemId: number) => saveReview(async (packId, config) => {
    const preferredItem = await setPreferredVNAssetItem(packId, itemId, config);
    return (items) => items.map((item) => item.slot_id === preferredItem.slot_id
      ? { ...item, preferred: item.id === preferredItem.id } : item);
  });

  const handleLoadPreview = useCallback(async (itemId: number, signal: AbortSignal) => {
    const { pack, scope } = captureReviewPack();
    if (!await verifyReviewOwner() || signal.aborted || !matchesReviewView(scope, pack.id)) {
      throw new DOMException('The preview is no longer current.', 'AbortError');
    }
    const blob = await getVNAssetItemPreview(pack.id, itemId, {
      baseURL: scope.server, headers: buildAuthHeaders(), signal,
    });
    if (!matchesReviewView(scope, pack.id)) {
      throw new DOMException('The preview is no longer current.', 'AbortError');
    }
    return blob;
  }, [captureReviewPack, matchesReviewView, verifyReviewOwner]);

  const deriveDraft = (item: VNAssetItem, depth?: { slotId: number; file: File }) =>
    saveReview(async (packId, config) => {
      if (item.pack_id !== packId) throw new Error('Select the original pack and try again.');
      const image = depth?.file ?? await handleLoadPreview(item.id, new AbortController().signal);
      const key = depth ? createVNAssetIdempotencyKey('vn-depth') : `vn-cutout-v1-${item.id}-${item.generated_file_id}`;
      const draft = await uploadVNDerivedAsset(packId, item, image, key, config, depth?.slotId);
      return (current) => [draft, ...current.filter((entry) => entry.id !== draft.id)];
    }, true);

  const handleOpenImportedPack = async (packId: number, config: ApiRequestConfig) => {
    const capture = recovery.captureCurrent();
    if (!capture) return;
    const sourceSelection = selectedPackIdRef.current;
    const nextPacks = await listVNAssetPacks(config);
    if (!recovery.isCurrent(capture)) return;
    setPacks(nextPacks);
    if (selectedPackIdRef.current !== sourceSelection) return;
    const pack = nextPacks.find((candidate) => candidate.id === packId);
    if (!pack) throw new Error('Imported pack is unavailable.');
    setSelectedPack(pack);
    setActiveWorkflowStep('review');
  };

  return (
    <main className="min-h-screen bg-bg text-text">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-6 px-6 py-6">
        <header className="flex flex-col gap-3 border-b border-border pb-4">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold">VN asset packs</h1>
            <Badge variant={readiness?.ready ? 'success' : 'warning'}>{readinessBadge}</Badge>
          </div>
          <p className="max-w-3xl text-sm text-text-muted">
            Offline visual-novel asset setup for character sprites, backgrounds, CGs, and reviewable generated variants.
          </p>
          <div className="flex flex-wrap gap-1" role="tablist" aria-label="VN asset workflow">
            {workflowSteps.map((step) => {
              const Icon = step.icon;
              const active = activeWorkflowStep === step.key;

              return (
                <Button
                  key={step.key}
                  aria-selected={active}
                  className="gap-2"
                  onClick={() => setActiveWorkflowStep(step.key)}
                  role="tab"
                  size="sm"
                  type="button"
                  variant={active ? 'primary' : 'secondary'}
                >
                  <Icon aria-hidden className="h-4 w-4" />
                  {step.label}
                </Button>
              );
            })}
          </div>
        </header>
        {ready && (
          <OperationsPanel
            key={accountRevision + '-' + verifiedRevision}
            captureCurrent={captureCurrent}
            isCurrent={isCurrent}
          />
        )}

        {isLoading && <p className="text-sm text-text-muted">Loading VN asset packs...</p>}
        {error && (
          <div role="alert" className="rounded-md border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger">
            {error}
          </div>
        )}
        {recovery.error && (
          <div role="alert" className="flex flex-col gap-2 border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger">
            <p>{recovery.error}</p>
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" variant="secondary" className="gap-2" onClick={() => void recovery.verify()}>
                <RefreshCw aria-hidden className="h-4 w-4" /> Retry recovery check
              </Button>
              {recovery.unreadable && <>
                <label className="flex items-start gap-2">
                  <input type="checkbox" checked={discardConfirmed} onChange={(event) => setDiscardConfirmed(event.target.checked)} />
                  I checked server status. Discarding does not cancel accepted work and may allow duplicate generation.
                </label>
                <Button size="sm" variant="secondary" className="gap-2" disabled={!discardConfirmed} onClick={() => {
                  setDiscardConfirmed(false);
                  recovery.discardUnreadable();
                }}><Trash2 aria-hidden className="h-4 w-4" /> Discard unreadable requests</Button>
              </>}
            </div>
          </div>
        )}

        <section className="grid grid-cols-1 gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
          <PackList
            packs={packs}
            selectedPackId={selectedPack?.id}
            onSelectPack={(pack) => {
              setSelectedPack(pack);
              setActiveWorkflowStep('matrix');
            }}
          />

          <div className="grid min-w-0 grid-cols-1 gap-4">
            <PackSetup
              isCreating={isCreating}
              primaryCharacterId={primaryCharacterId}
              title={title}
              onCreatePack={handleCreatePack}
              onPrimaryCharacterIdChange={setPrimaryCharacterId}
              onTitleChange={setTitle}
            />

            <section className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(320px,420px)]">
              <div className="rounded-md border border-border bg-surface p-4">
                <h2 className="mb-4 text-lg font-semibold">Selected pack</h2>
                {selectedPack ? (
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <p className="text-xs uppercase tracking-normal text-text-muted">Selected pack</p>
                      <p className="font-medium">Selected pack: {selectedPack.title}</p>
                    </div>
                    <div>
                      <p className="text-xs uppercase tracking-normal text-text-muted">Character</p>
                      <p className="font-medium">Character {selectedPack.primary_character_id}</p>
                      {selectedPack.cast && <p>Guest {selectedPack.cast.guest}</p>}
                    </div>
                    <div>
                      <p className="text-xs uppercase tracking-normal text-text-muted">Plan</p>
                      <p className="font-medium">
                        {plannedAssetLabel(selectedPack.planned_output_count ?? 0)}
                      </p>
                    </div>
                  </div>
                ) : (
                  <p className="text-sm text-text-muted">Create or select a pack to start planning assets.</p>
                )}
              </div>

              <ReadinessPanel readiness={readiness} />
            </section>

            <section className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(320px,420px)]">
              <MatrixEditor
                isApplying={isApplyingMatrix}
                matrix={starterMatrix}
                selectedPackId={selectedPack?.id}
                onApplyMatrix={handleApplyStarterMatrix}
              />
              <div className="min-w-0">
                {savedCommand && <div role="status" className="mb-3 flex flex-wrap items-center justify-between gap-2 border-l-2 border-warn px-3 py-2 text-sm">
                  <p className="min-w-0 break-words">Unconfirmed {savedCommand.slotId === undefined ? 'Start' : `Retry for slot ${savedCommand.slotId}`} request.</p>
                  <Button size="sm" variant="secondary" className="gap-2" disabled={!recovery.ready || !!selectedCommand || loadedPackId !== selectedPack?.id}
                    onClick={() => void runGeneration(undefined, true)}>
                    <RotateCcw aria-hidden className="h-4 w-4" /> Recover pending request
                  </Button>
                </div>}
                <GenerationMonitor
                  generation={generation}
                  isCancelling={isCancellingGeneration}
                  isStarting={isStartingGeneration}
                  slots={slots}
                  onCancelGeneration={handleCancelGeneration}
                  onStartGeneration={() => void runGeneration()}
                  onRetrySlot={(slotId) => void runGeneration(slotId)}
                  retryingSlotId={retryingSlotId}
                  disabled={loadedPackId !== selectedPack?.id || !recovery.ready || !!savedCommand}
                  onRefresh={selectedPack ? handleRefreshGeneration : undefined}
                  preflight={currentPreflight}
                  preflightError={preflightError}
                />
              </div>
            </section>

            <ReviewBoard
              key={`${accountRevision}:${selectedPack?.id ?? 'no-pack'}`}
              items={reviewAvailable && reviewSnapshot ? reviewSnapshot.items : []}
              reviewBusy={reviewBusy}
              spriteSlotIds={slots.filter((slot) => slot.asset_type === 'sprite').map((slot) => slot.id)}
              depthSlots={slots.filter((slot) => slot.asset_type === 'depth_companion')}
              onCutout={reviewAvailable && recovery.ready ? deriveDraft : undefined}
              onDepth={reviewAvailable && recovery.ready ? deriveDraft : undefined}
              suspended={reviewAvailable && !recovery.ready}
              onBulkReview={reviewAvailable ? handleBulkReview : undefined}
              onSetPreferred={reviewAvailable ? handleSetPreferred : undefined}
              onLoadPreview={reviewAvailable && recovery.ready ? handleLoadPreview : undefined}
            />

            <PortabilityPanel
              key={accountRevision}
              selectedPack={selectedPack}
              recovery={recovery}
              onOpenImportedPack={handleOpenImportedPack}
            />
          </div>
        </section>
      </div>
    </main>
  );
}
