"""Real AuthNZ accounting and house byte validation for private retention staging."""

from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

import pytest

from tldw_Server_API.tests.AuthNZ.conftest import isolated_test_environment  # noqa: F401
from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env

SCRIPT = r"""
import asyncio, hashlib, io, json, os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from starlette.datastructures import UploadFile
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database, bootstrap_single_user_profile
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, original_quota_json
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaConflictError, NativeQuotaOwner
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Chat.native_chat_assets import NativeChatAssetIO
from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner, native_asset_retention_request_digest
from tldw_Server_API.app.api.v1.schemas.native_fork_schemas import NativeScopeV1, NativeAssetRetentionRequestV1

async def exercise_registration(db, adapter, native, owner, value, admission, kwargs, content, case):
    import pytest
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
    from tldw_Server_API.app.core.Chat import native_storage_provisioning as provisioning
    from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeRetentionStorage
    from tldw_Server_API.app.core.Storage.native_storage_authority import (
        managed_native_root, native_authority_snapshot_digest,
    )

    quota_owner = kwargs['quota_owner']
    service = kwargs['quota_service']
    pool_id = await native.subject_pool_identity(quota_owner.user_id)
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=admission.owner_namespace_id)
    subject = await native.resolve_original_chat_subject(
        client_id=admission.client_id, owner_namespace_id=admission.owner_namespace_id,
    )
    root = managed_native_root(subject.user_id)
    host = 'test-host'
    candidate = {key: val for key, val in kwargs.items() if key not in {'quota_owner', 'quota_service'}}

    def claim_attempt():
        with db.transaction() as conn:
            return db.native_forks.claim_retention_attempt(owner, value, admission=admission, conn=conn)

    async def register(host_id=host):
        return await adapter.register_retention_candidate(
            owner, value, attempt.generation, native=native, host_id=host_id,
            quota_owner=quota_owner, **candidate,
        )

    def rows():
        return tuple(
            [dict(row) for row in db.execute_query('SELECT * FROM ' + table).fetchall()]
            for table in ('native_chat_asset_candidates', 'native_chat_transfers', 'native_chat_quota_intents')
        )

    async def exercise_candidate_seal():
        first = await register()
        seal = adapter.seal_retention_candidate

        async def seal_candidate(host_id=host, quota=service):
            return await seal(
                owner, value, attempt.generation, candidate['candidate_id'],
                quota_owner=quota_owner, quota_service=quota, host_id=host_id,
            )

        locks = root / '_locks' / 'native-candidates'
        staging = root / '_uploads' / candidate['upload_id']
        namespace = root / 'blobs' / 'v2' / candidate['namespace_id']
        receipt_file = staging / '.native-registration.json'

        def assert_before_physical():
            assert not list(locks.iterdir()) and not staging.exists() and not namespace.exists()
            assert rows()[1][0]['physical_registration_json'] is None

        def original_inodes():
            (guard,) = locks.iterdir()
            return tuple(path.stat().st_ino for path in (guard, staging, namespace, receipt_file))

        assert_before_physical()
        if case == 'registration_seal_wrong_host':
            with pytest.raises(NativeStorageUnavailable):
                await seal_candidate('different-host')
            assert_before_physical()
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0
            return

        if case == 'registration_seal_verification_expired':
            verify = provisioning.require_ready_native_storage_root

            async def verify_and_expire(*args, **options):
                await verify(*args, **options)
                with db.transaction() as conn:
                    conn.execute(
                        'UPDATE native_chat_operations SET lease_expires_at = ?',
                        ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),),
                    )

            with patch.object(provisioning, 'require_ready_native_storage_root', verify_and_expire):
                with pytest.raises(ValueError, match='stale_attempt'):
                    await seal_candidate()
            assert_before_physical()
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0
            return

        if case == 'registration_seal_released':
            key = candidate['candidate_id']
            await service.reserve_native_bytes(quota_owner, key, len(content), chat_subject=subject)
            assert (await service.release_native_bytes(quota_owner, key)).state == 'released'
            with pytest.raises(ValueError, match='quota_reservation_unconfirmed'):
                await seal_candidate()
            assert_before_physical()
            assert rows()[1][0]['reserve_ack_json'] is None
            return

        if case == 'registration_seal_incomplete':
            mkdir = os.mkdir

            def stop_before_namespace(name, *args, **options):
                if name == candidate['namespace_id'] and options.get('dir_fd') is not None:
                    raise OSError('simulated registration interruption')
                return mkdir(name, *args, **options)

            with patch.object(os, 'mkdir', stop_before_namespace):
                with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                    await seal_candidate()
            (partial_guard,) = locks.iterdir()
            partial_guard.rename(root.parent / 'held-original-guard.lock')
            staging.rename(root.parent / 'held-original-staging')
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await seal_candidate()
            assert_before_physical()
            assert rows()[1][0]['blocker_code'] == 'native_storage_identity_mismatch'
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == len(content)
            return

        if case in {'registration_seal_lost_quota', 'registration_seal_expired'}:
            reserve = service.reserve_native_bytes

            async def interrupt_reserve(*args, **options):
                receipt = await reserve(*args, **options)
                if case == 'registration_seal_lost_quota':
                    raise RuntimeError('lost reserve reply')
                with db.transaction() as conn:
                    conn.execute(
                        'UPDATE native_chat_operations SET lease_expires_at = ?',
                        ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),),
                    )
                return receipt

            with patch.object(service, 'reserve_native_bytes', interrupt_reserve):
                if case == 'registration_seal_lost_quota':
                    with pytest.raises(RuntimeError, match='lost reserve reply'):
                        await seal_candidate()
                else:
                    with pytest.raises(ValueError, match='stale_attempt'):
                        await seal_candidate()
            assert_before_physical()
            assert rows()[1][0]['reserve_ack_json'] is None and rows()[2][0]['state'] == 'pending'
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == len(content)
            if case == 'registration_seal_expired':
                return

        if case == 'registration_seal_lost_commit':
            with patch.object(db.native_assets, 'seal_registered_retention_storage',
                              side_effect=ValueError('seal commit interrupted')):
                with pytest.raises(ValueError, match='seal commit interrupted'):
                    await seal_candidate()
            assert rows()[1][0]['physical_registration_json'] is None
            assert rows()[1][0]['reserve_ack_json'] is not None and rows()[2][0]['state'] == 'confirmed'
            before_replay = original_inodes()
            assert await seal_candidate() == first
            assert original_inodes() == before_replay
        elif case == 'registration_seal_lazy_service':
            uninitialized = StorageQuotaService()
            assert uninitialized.db_pool is None
            assert await seal_candidate(quota=uninitialized) == first
        else:
            assert await seal_candidate() == first

        before = rows()
        stored = before[1][0]
        seal_json = stored['physical_registration_json']
        assert seal_json == receipt_file.read_text()
        assert hashlib.sha256(seal_json.encode()).hexdigest() == stored['physical_registration_digest']
        assert stored['reserve_ack_json'] is not None and before[2][0]['state'] == 'confirmed'
        assert json.loads(stored['reserve_ack_json'])['original_quota_json'] == original_quota_json(
            subject.owner_namespace_id, subject.user_pool_id, (subject.user_pool_id,),
        )
        assert before[0][0]['state'] == 'reserved'
        assert set(staging.iterdir()) == {receipt_file} and not list(namespace.iterdir())
        assert (await service.native_usage(quota_owner.user_id))['bytes'] == len(content)

        if case == 'registration_seal_replaced':
            staging.rename(staging.with_name('original-upload'))
            staging.mkdir(mode=0o700)
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await seal_candidate()
            assert not list(staging.iterdir())
            stored = rows()[1][0]
            assert stored['physical_registration_json'] == seal_json
            assert stored['blocker_code'] == 'native_storage_identity_mismatch'
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == len(content)
            return

        old_inodes = original_inodes()
        with patch.object(service, 'reserve_native_bytes', side_effect=AssertionError('replay tried to allocate')):
            assert await seal_candidate() == first
            if case == 'registration_seal_success':
                from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservationStore

                with patch.object(NativeQuotaReservationStore, 'resolve_registered', return_value=None):
                    with pytest.raises(ValueError, match='quota_reservation_unconfirmed'):
                        await seal_candidate()
        assert await register() == first
        assert original_inodes() == old_inodes and rows() == before
        op = (owner, value.operation_kind, value.operation_id, value.request_digest)
        with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
            adapter.publish(*op, attempt.generation, first.candidate_id, chunk_indexes=[0])

    async def exercise_registered_publication():
        key = candidate['candidate_id']
        await register()
        await adapter.seal_retention_candidate(
            owner, value, attempt.generation, key, quota_owner=quota_owner, quota_service=service, host_id=host,
        )
        sealed = rows()[1][0]
        final = root / sealed['storage_key']
        original = json.loads(sealed['physical_registration_json'])['entries']

        async def publish(payload=content):
            filename = 'source.pdf' if case == 'registration_publish_empty_pdf' else 'reviewed.txt'
            upload = UploadFile(file=io.BytesIO(payload), filename=filename)
            try:
                return await adapter.publish_registered_retention_upload(
                    owner, value, attempt.generation, key, upload=upload,
                    quota_owner=quota_owner, quota_service=service, host_id=host,
                )
            finally:
                await upload.close()

        if case == 'registration_publish_bad_payload':
            with pytest.raises(ValueError, match='native_asset_content_mismatch'):
                await publish(b'a' * len(content))
            assert not final.exists() and rows()[1][0]['prepared_proof_json'] is None
            return
        if case == 'registration_publish_empty_pdf':
            with pytest.raises(ValueError, match='native_upload_validation_failed'):
                await publish()
            assert not final.exists() and rows()[1][0]['prepared_proof_json'] is None
            return
        if case == 'registration_publish_released':
            assert (await service.release_native_bytes(quota_owner, key)).state == 'released'
            with pytest.raises(ValueError, match='quota_reservation_unconfirmed'):
                await publish()
            assert not final.exists() and rows()[1][0]['prepared_proof_json'] is None
            return
        if case == 'registration_publish_stale':
            read_upload = adapter._read_candidate_upload

            async def read_and_expire(*args):
                result = await read_upload(*args)
                with db.transaction() as conn:
                    conn.execute(
                        'UPDATE native_chat_operations SET lease_expires_at = ?',
                        ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),),
                    )
                return result

            with patch.object(adapter, '_read_candidate_upload', read_and_expire):
                with pytest.raises(ValueError, match='stale_attempt'):
                    await publish()
            assert not final.exists() and rows()[1][0]['prepared_proof_json'] is None
            staging = root / '_uploads' / candidate['upload_id']
            assert [entry.name for entry in staging.iterdir()] == ['.native-registration.json']
            return
        if case == 'registration_publish_block_survives_seal':
            from tldw_Server_API.app.core.Chat import native_storage_publication

            with patch.object(native_storage_publication, '_publish_scratch', side_effect=RuntimeError('publish interrupted')):
                with pytest.raises(RuntimeError, match='publish interrupted'):
                    await publish()
            scratch = root / '_uploads' / candidate['upload_id'] / '.native-payload.tmp'
            assert scratch.read_bytes() == content
            with scratch.open('r+b') as existing:
                existing.write(b'x')
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await publish()
            blocked = rows()
            assert blocked[1][0]['blocker_code'] == 'native_storage_identity_mismatch'
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await adapter.seal_retention_candidate(
                    owner, value, attempt.generation, key, quota_owner=quota_owner, quota_service=service, host_id=host,
                )
            assert rows() == blocked and not final.exists()
            return
        if case in {'registration_publish_cancelled', 'registration_publish_cancelled_admission'}:
            import threading

            entered = asyncio.Event()
            finish_transaction = threading.Event()
            loop = asyncio.get_running_loop()
            mark_prepared = db.native_assets.mark_registered_retention_prepared
            read_transfer = adapter._read_retention_transfer
            drain_worker = asyncio.wait
            admission_reads = 0
            event_thread = threading.current_thread()

            def hold():
                loop.call_soon_threadsafe(entered.set)
                assert finish_transaction.wait(timeout=10)

            def hold_after_store_write(*args, **options):
                result = mark_prepared(*args, **options)
                hold()
                return result

            def hold_after_guarded_admission(*args, **options):
                nonlocal admission_reads
                result = read_transfer(*args, **options)
                if threading.current_thread() is not event_thread:
                    admission_reads += 1
                    if admission_reads == 2:
                        hold()
                return result

            async def observe_worker_drain(*args, **options):
                if asyncio.current_task() is writer:
                    finish_transaction.set()
                return await drain_worker(*args, **options)

            cancelled_before_write = case == 'registration_publish_cancelled_admission'
            barrier = (
                patch.object(adapter, '_read_retention_transfer', hold_after_guarded_admission)
                if cancelled_before_write else
                patch.object(db.native_assets, 'mark_registered_retention_prepared', hold_after_store_write)
            )
            with barrier, patch.object(asyncio, 'wait', observe_worker_drain):
                writer = asyncio.create_task(publish())
                try:
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    writer.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await writer
                finally:
                    finish_transaction.set()
            if cancelled_before_write:
                assert not final.exists()
                staging = root / '_uploads' / candidate['upload_id']
                assert [entry.name for entry in staging.iterdir()] == ['.native-registration.json']
                first_inode = None
            else:
                assert final.read_bytes() == content
                first_inode = final.stat().st_ino
            assert rows()[0][0]['state'] == 'reserved' and rows()[1][0]['prepared_proof_json'] is None
        elif case == 'registration_publish_lost_ack':
            with patch.object(db.native_assets, 'mark_registered_retention_prepared',
                              side_effect=ValueError('prepared commit interrupted')):
                with pytest.raises(ValueError, match='prepared commit interrupted'):
                    await publish()
            assert final.read_bytes() == content
            first_inode = final.stat().st_ino
            assert rows()[0][0]['state'] == 'reserved' and rows()[1][0]['prepared_proof_json'] is None
        else:
            first_inode = None

        with patch.object(service, 'reserve_native_bytes', side_effect=AssertionError('retry tried to allocate')):
            prepared = await publish()
            assert prepared.state == 'prepared'
            before = rows()
            if first_inode is not None:
                assert final.stat().st_ino == first_inode
            assert await publish() == prepared

        sealed_after = before[1][0]
        proof = json.loads(sealed_after['prepared_proof_json'])
        byte_file = final.stat()
        assert (proof['device'], proof['inode']) == (byte_file.st_dev, byte_file.st_ino)
        assert proof['storage_key'] == before[0][0]['storage_key'] == sealed['storage_key']
        assert proof['physical_registration_digest'] == sealed['physical_registration_digest']
        assert final.read_bytes() == content and rows() == before
        for relative, identity in original.items():
            entry = (root / relative).stat()
            assert [entry.st_dev, entry.st_ino] == identity
        assert (await service.native_usage(quota_owner.user_id))['bytes'] == len(content)
        assert db.execute_query('SELECT COUNT(*) FROM native_chat_asset_claims').fetchone()[0] == 0

        if case == 'registration_publish_replaced':
            original_file = final.with_name('displaced-original')
            final.rename(original_file)
            final.write_bytes(content)
            original_file.rename(root.parent / 'held-original-published')
            replacement = final.stat().st_ino
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await publish()
            saved = rows()[1][0]
            assert saved['blocker_code'] == 'native_storage_identity_mismatch'
            assert saved['prepared_proof_json'] == sealed_after['prepared_proof_json']
            assert final.stat().st_ino == replacement and final.read_bytes() == content

    async def exercise_terminal_metadata(key, transfer, staging):
        from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetReceipt
        from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import bind, persisted_receipt
        from tldw_Server_API.tests.DB_Management.test_native_settled_asset_redaction import _advance_to_redaction

        anchor = root / '.native' / 'erased' / (transfer['storage_namespace_id'] + '.json')
        namespace = root / 'blobs' / 'v2' / transfer['storage_namespace_id']
        (guard,) = (root / '_locks' / 'native-candidates').iterdir()
        guard_inode = guard.stat().st_ino
        original_intents = rows()
        account = {'pool': native.db_pool, 'user_id': quota_owner.user_id}
        receipt = await persisted_receipt(account, db, 'registered-terminal-' + case)
        with patch.dict(os.environ, {'CHAT_ERASURE_ENABLED': 'true'}):
            with db.transaction() as conn:
                db.native_owners.acknowledge_writer_cutover(
                    owner_namespace_id=admission.owner_namespace_id, expected_epoch=admission.epoch,
                    protocol_version=1, conn=conn,
                )
            epoch = bind(db, receipt)

        async def erase(closed_epoch=epoch.closed_epoch):
            return await adapter.erase_settled_metadata(
                owner, closed_epoch=closed_epoch, candidate_id=key, attempt_generation=attempt.generation,
                quota_service=service, host_id=host,
            )

        def acknowledged():
            with db.transaction() as conn:
                return db.native_erasure.get_settlement(epoch.closed_epoch, key, attempt.generation, conn=conn)

        with pytest.raises(ValueError, match='native_erasure_phase_stale'):
            await erase()
        assert staging.is_dir() and namespace.is_dir() and not anchor.exists()
        with db.transaction() as conn:
            epoch = _advance_to_redaction(db, epoch, conn=conn)
        with pytest.raises(ValueError, match='native_erasure_epoch_missing'):
            await erase(epoch.closed_epoch + 1)
        assert rows() == original_intents and acknowledged() is None

        if case == 'registration_reclaim_terminal_missing_quota':
            from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservationStore

            with patch.object(NativeQuotaReservationStore, 'resolve_registered', return_value=None):
                with pytest.raises(NativeStorageUnavailable, match='native_reservation_identity_mismatch'):
                    await erase()
            assert staging.is_dir() and namespace.is_dir() and not anchor.exists()
            assert rows() == original_intents and acknowledged() is None

        if case == 'registration_reclaim_terminal_foreign':
            foreign = staging / 'foreign-metadata.json'
            foreign.write_bytes(b'belongs to another operation')
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await erase()
            assert foreign.read_bytes() == b'belongs to another operation'
            assert namespace.is_dir() and not anchor.exists() and acknowledged() is None
            assert rows()[1][0]['blocker_code'] == 'native_storage_identity_mismatch'
            assert (await service.resolve_native_reservation(quota_owner, key)).state == 'released'
            return

        if case == 'registration_reclaim_terminal_lost_physical_ack':
            record = db.native_erasure.record_settlement

            def lose_ack(*args, **kwargs):
                record(*args, **kwargs)
                raise RuntimeError('lost ChaCha terminal write')

            with patch.object(db.native_erasure, 'record_settlement', lose_ack):
                with pytest.raises(RuntimeError, match='lost ChaCha terminal write'):
                    await erase()
            assert anchor.exists() and not staging.exists() and not namespace.exists()
            assert acknowledged() is None
            assert (await service.resolve_native_reservation(quota_owner, key)).state == 'released'

        if case == 'registration_reclaim_terminal_lost_quota_ack':
            erase_quota = service.erase_released_reservation

            async def lose_quota_ack(*args, **kwargs):
                assert not db._connection_state().conn.in_transaction
                physical = acknowledged()
                assert physical.physical_erased and not physical.quota_erased
                assert (await erase_quota(*args, **kwargs)).quota_erased
                raise RuntimeError('lost AuthNZ terminal reply')

            with patch.object(service, 'erase_released_reservation', lose_quota_ack):
                with pytest.raises(RuntimeError, match='lost AuthNZ terminal reply'):
                    await erase()
            assert acknowledged().physical_erased and not acknowledged().quota_erased
            assert anchor.exists() and not staging.exists() and not namespace.exists()

        if case == 'registration_reclaim_terminal_changed_after_quota':
            erase_quota = service.erase_released_reservation
            foreign = staging / 'unrecognized.json'

            async def change_after_quota(*args, **kwargs):
                terminal = await erase_quota(*args, **kwargs)
                staging.mkdir()
                foreign.write_bytes(b'unknown after physical acknowledgment')
                return terminal

            with patch.object(service, 'erase_released_reservation', change_after_quota):
                with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                    await erase()
            physical = acknowledged()
            assert physical.physical_erased and not physical.quota_erased
            assert await native.resolve_erased_reservation(physical.identity) == ErasedAssetReceipt(physical.identity, True, True)
            assert foreign.read_bytes() == b'unknown after physical acknowledgment'
            assert rows()[1][0]['blocker_code'] == 'native_storage_identity_mismatch'
            with db.transaction() as conn:
                assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 0
            return

        old_anchor = anchor.stat().st_ino if anchor.exists() else None
        if case == 'registration_reclaim_terminal_concurrent':
            result, replay = await asyncio.gather(erase(), erase())
            assert replay == result
        else:
            result = await erase()
        assert result == ErasedAssetReceipt(result.identity, physical_erased=True, quota_erased=True)
        assert result.identity.candidate_id == key and result.identity.pool_ids == (pool_id,)
        assert result.identity.owner_namespace_id == admission.owner_namespace_id
        assert acknowledged() == await native.resolve_erased_reservation(result.identity) == result
        assert not staging.exists() and not namespace.exists() and guard.stat().st_ino == guard_inode
        anchor_inode = anchor.stat().st_ino
        if old_anchor is not None:
            assert anchor_inode == old_anchor
        terminal = anchor.read_text()
        for descriptor in (transfer['expected_hash'], transfer['transfer_digest'], transfer['storage_key']):
            assert descriptor not in terminal
        assert json.loads(terminal)['version'] == 'native-erased-v2'
        assert not await native.db_pool.fetch(
            'SELECT * FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?', quota_owner.user_id, key,
        )
        with db.transaction() as conn:
            assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
            assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 0
            assert conn.execute('SELECT operation_id FROM native_chat_erased_keys').fetchone()['operation_id'] == value.operation_id
            assert conn.execute('SELECT COUNT(*) FROM native_chat_operations').fetchone()[0] == 0
        assert rows() == ([], [], [])
        assert await erase() == result
        assert anchor.stat().st_ino == anchor_inode and anchor.read_text() == terminal
        with pytest.raises(NativeStorageUnavailable, match='native_reservation_erased'):
            await service.reserve_native_bytes(quota_owner, key, len(content), chat_subject=subject)

    async def exercise_registered_reclamation():
        key = candidate['candidate_id']
        await register()
        options = dict(quota_owner=quota_owner, quota_service=service, host_id=host)
        await adapter.seal_retention_candidate(owner, value, attempt.generation, key, **options)
        sealed = rows()[1][0]
        final = root / sealed['storage_key']
        staging = root / '_uploads' / sealed['upload_id']
        removal = staging / '.native-removal.json'
        closed_owner = case == 'registration_reclaim_closed'
        if not closed_owner:
            await adapter.publish_registered_retention_upload(
                owner, value, attempt.generation, key,
                upload=UploadFile(file=io.BytesIO(content), filename='reviewed.txt'),
                **options,
            )
            assert final.read_bytes() == content

        async def reclaim():
            return await adapter.reclaim_registered_retention_candidate(
                owner, value, attempt.generation, key, **options,
            )

        assert not await reclaim()
        assert not removal.exists()
        charged = (await service.native_usage(quota_owner.user_id))['bytes']
        assert charged == len(content)
        with db.transaction() as conn:
            conn.execute(
                'UPDATE native_chat_operations SET lease_expires_at = ? WHERE operation_id = ?',
                ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), value.operation_id),
            )
            if closed_owner:
                db.native_owners.close_admission(owner.client_id, expected_epoch=admission.epoch, conn=conn)

        if case == 'registration_reclaim_foreign_file':
            original = root.parent / 'held-original-published'
            final.rename(original)
            final.write_bytes(content)
            foreign = final.stat().st_ino
            with patch.object(service, 'release_verified_native_bytes', side_effect=AssertionError('released unknown bytes')):
                with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                    await reclaim()
            transfer = rows()[1][0]
            assert transfer['removal_proof_json'] is transfer['release_ack_json'] is None
            assert transfer['blocker_code'] == 'native_storage_identity_mismatch'
            assert final.stat().st_ino == foreign and final.read_bytes() == original.read_bytes()
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == charged
            return

        if case == 'registration_reclaim_missing_allocation':
            from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservationStore

            with patch.object(NativeQuotaReservationStore, 'resolve_registered', return_value=None):
                with pytest.raises(ValueError, match='quota_release_unconfirmed'):
                    await reclaim()
            assert final.read_bytes() == content and not removal.exists()
            assert rows()[1][0]['removal_proof_json'] is None
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == charged

        if case == 'registration_reclaim_lost_removal':
            record = db.native_assets.record_registered_retention_removal

            def lose_removal(*args, **kwargs):
                record(*args, **kwargs)
                raise RuntimeError('lost ChaCha removal transaction')

            with patch.object(db.native_assets, 'record_registered_retention_removal', lose_removal):
                with pytest.raises(RuntimeError, match='lost ChaCha removal transaction'):
                    await reclaim()
            assert not final.exists() and removal.exists()
            assert rows()[0][0]['state'] == 'reclaiming' and rows()[1][0]['removal_proof_json'] is None
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == charged

        if case == 'registration_reclaim_lost_release':
            release = service.release_verified_native_bytes

            async def lose_release(*args, **kwargs):
                assert not db._connection_state().conn.in_transaction
                assert not final.exists()
                assert rows()[1][0]['removal_proof_json'] is not None
                intents = {row['intent_kind']: row['state'] for row in rows()[2]}
                assert intents == {'reserve': 'confirmed', 'release': 'pending'}
                assert (await release(*args, **kwargs)).state == 'released'
                raise RuntimeError('lost original release reply')

            with patch.object(service, 'release_verified_native_bytes', lose_release):
                with pytest.raises(RuntimeError, match='lost original release reply'):
                    await reclaim()
            assert rows()[0][0]['state'] == 'reclaiming' and rows()[1][0]['release_ack_json'] is None
            assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0

        original_removal = removal.stat().st_ino if removal.exists() else None
        if case == 'registration_reclaim_concurrent':
            assert sorted(await asyncio.gather(reclaim(), reclaim())) == [False, True]
        else:
            assert await reclaim()
        assert not final.exists() and removal.exists()
        if original_removal is not None:
            assert removal.stat().st_ino == original_removal
        saved = rows()
        assert saved[0][0]['state'] == 'discarded'
        proof, released = (json.loads(saved[1][0][field]) for field in ('removal_proof_json', 'release_ack_json'))
        assert proof['transfer_digest'] == sealed['transfer_digest']
        assert proof['physical_registration_digest'] == sealed['physical_registration_digest']
        assert released['state'] == 'released' and released['pool_ids'] == [pool_id]
        assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0
        ledger = await native.db_pool.fetch(
            'SELECT candidate_key,state,original_quota_json FROM native_chat_quota_reservations WHERE user_id=?',
            quota_owner.user_id,
        )
        assert [dict(row) for row in ledger] == [{
            'candidate_key': key,
            'state': 'released',
            'original_quota_json': original_quota_json(subject.owner_namespace_id, pool_id, (pool_id,)),
        }]
        with patch.object(service, 'release_verified_native_bytes', side_effect=AssertionError('discarded candidate re-released')):
            assert not await reclaim()
        assert rows() == saved
        if case.startswith('registration_reclaim_terminal_'):
            await exercise_terminal_metadata(key, saved[1][0] | {'expected_hash': saved[0][0]['expected_hash']}, staging)

    if case == 'registration_missing':
        attempt = claim_attempt()
        with pytest.raises(NativeStorageUnavailable):
            await register()
        assert rows() == ([], [], []) and not root.exists()
        return

    setup = dict(subject=subject, host_id=host, native=native, confirm_drained=True)
    if case == 'registration_inventory_unknown':
        attempt = claim_attempt()
        with db.transaction() as conn:
            db.native_assets.reserve_retention_candidate(owner, value, attempt.generation, conn=conn, **candidate)
        before = rows()
        with pytest.raises(NativeStorageUnavailable, match='native_authority_inventory_unproven'):
            await provisioning.provision_native_storage(**setup)
        assert rows() == before and not root.exists()
        assert await native.db_pool.fetchval('SELECT COUNT(*) FROM native_storage_authorities') == 0
        return

    marker = root / '.native' / 'authority.json'
    if case in {'registration_changed_after_intent', 'registration_changed_after_seal'}:
        after_seal = case == 'registration_changed_after_seal'
        method = 'finish_authority_provisioning' if after_seal else 'begin_authority_provisioning'
        transition = getattr(native, method)

        async def change_configured_catalog(**options):
            result = await transition(**options)
            os.environ['TLDW_CONTENT_DB_BACKEND'] = 'different-catalog-fixture'
            return result

        with patch.dict(os.environ), patch.object(native, method, change_configured_catalog):
            with pytest.raises(NativeStorageUnavailable, match='native_authority_inventory_unproven'):
                await provisioning.provision_native_storage(**setup)
        interrupted = await native.db_pool.fetchone('SELECT state,blocker_code FROM native_storage_authorities')
        assert interrupted is not None
        assert dict(interrupted) == {'state': 'blocked', 'blocker_code': 'native_authority_inventory_unproven'}
        assert root.exists() == after_seal and rows() == ([], [], [])
        return

    if case == 'registration_interrupted':
        create = provisioning._create_native_storage_root

        def interrupted(*args, **options):
            create(*args, **options)
            raise NativeStorageUnavailable('native_storage_identity_mismatch')

        with patch.object(provisioning, '_create_native_storage_root', interrupted):
            with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
                await provisioning.provision_native_storage(**setup)
        first = await native.db_pool.fetchone(
            'SELECT authority_id,root_generation,state,blocker_code FROM native_storage_authorities',
        )
        assert first['state'] == 'blocked' and first['blocker_code'] == 'native_storage_identity_mismatch'
        marker_identity = marker.stat().st_ino
        with pytest.raises(NativeStorageUnavailable, match='native_authority_not_ready'):
            await provisioning.provision_native_storage(**setup)
        assert marker.stat().st_ino == marker_identity and rows() == ([], [], [])
        return

    begin = native.begin_authority_provisioning

    async def observe_begin(**options):
        ids = await begin(**options)
        assert await native.db_pool.fetchval(
            'SELECT state FROM native_storage_authorities WHERE authority_id=?', ids[0],
        ) == 'provisioning'
        assert not root.exists()
        return ids

    with patch.object(native, 'begin_authority_provisioning', observe_begin):
        authority = await provisioning.provision_native_storage(**setup)
    authority_id, generation = authority.authority_id, authority.root_generation
    attempt = claim_attempt()
    if case == 'registration_root_lost':
        marker.rename(marker.with_name('original-marker.json'))
        with pytest.raises(NativeStorageUnavailable, match='native_storage_identity_mismatch'):
            await register()
        assert rows() == ([], [], []) and not marker.exists()
        assert await native.db_pool.fetchval(
            'SELECT state FROM native_storage_authorities WHERE authority_id=?', authority_id,
        ) == 'blocked'
        return

    if case == 'registration_seal_filename_bound':
        candidate['upload_id'] = 'a' * 256
        with pytest.raises(ValueError, match='invalid_native_upload_identity'):
            await register()
        assert rows() == ([], [], [])
        assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0
        return

    if case.startswith('registration_seal_'):
        await exercise_candidate_seal()
        return

    if case.startswith('registration_publish_'):
        await exercise_registered_publication()
        return

    if case.startswith('registration_reclaim_'):
        await exercise_registered_reclamation()
        return

    storage = NativeRetentionStorage(subject, authority, quota_owner)
    if case == 'registration_legacy':
        with db.transaction() as conn:
            db.native_assets.reserve_retention_candidate(owner, value, attempt.generation, conn=conn, **candidate)
        before = rows()
        with pytest.raises(ValueError, match='native_transfer_conflict'):
            await register()
        assert rows() == before and before[1:] == ([], [])
    elif case == 'registration_rollback':
        original = db.native_assets._register_retention_transfer

        def interrupted(*args, **options):
            original(*args, **options)
            conn = options['conn']
            assert conn.execute('SELECT COUNT(*) FROM native_chat_transfers').fetchone()[0] == 1
            assert conn.execute('SELECT COUNT(*) FROM native_chat_quota_intents').fetchone()[0] == 1
            raise RuntimeError('registration interrupted')

        with db.transaction() as conn:
            caller = db.add_conversation({'character_id': None, 'title': 'Caller work'}, conn=conn)
            with patch.object(db.native_assets, '_register_retention_transfer', interrupted):
                with pytest.raises(RuntimeError, match='registration interrupted'):
                    db.native_assets.reserve_retention_candidate(
                        owner, value, attempt.generation, conn=conn, storage=storage, **candidate,
                    )
        assert rows() == ([], [], [])
        assert db.get_conversation_by_id(caller)['title'] == 'Caller work'
    else:
        first = await register()
        before = rows()
        assert first.state == 'reserved' and tuple(map(len, before)) == (1, 1, 1)
        saved = before[1][0]
        assert (saved['physical_authority_id'], saved['root_generation'], saved['quota_user_pool_id']) == (
            authority_id, generation, pool_id,
        )
        assert saved['authority_snapshot_digest'] == native_authority_snapshot_digest(authority)
        assert saved['reserve_ack_json'] is saved['physical_registration_json'] is None
        assert before[2][0]['state'] == 'pending'
        assert await register() == first and rows() == before
        with pytest.raises(NativeStorageUnavailable):
            await register(host_id='different-host')
        with db.transaction() as conn:
            changed = replace(storage, authority=replace(authority, root_inode=19))
            with pytest.raises(ValueError, match='native_transfer_conflict'):
                db.native_assets.reserve_retention_candidate(
                    owner, value, attempt.generation, conn=conn, storage=changed, **candidate,
                )

        op = (owner, value.operation_kind, value.operation_id, value.request_digest)
        byte_digest = hashlib.sha256(content).hexdigest()
        with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
            adapter.write_chunk(*op, attempt.generation, first.candidate_id, chunk_index=0,
                                payload=content, expected_hash='sha256:' + byte_digest)
        with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
            adapter.publish(*op, attempt.generation, first.candidate_id, chunk_indexes=[0])
        with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
            await adapter.reserve_quota(*op, attempt.generation, first.candidate_id,
                                        quota_owner=quota_owner, quota_service=service)
        with db.transaction() as conn:
            with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
                db.native_assets.mark_candidate_prepared(
                    *op, attempt.generation, first.candidate_id, byte_digest, len(content), candidate['mime_type'],
                    saved['storage_key'], now=datetime.now(timezone.utc), conn=conn,
                )
            conn.execute('UPDATE native_chat_operations SET lease_expires_at = ?',
                ((datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(),))
        with pytest.raises(ValueError, match='native_physical_registration_unsealed'):
            adapter.reclaim(*op, first.candidate_id)
        assert rows() == before
    assert not list((root / '_locks' / 'native-candidates').iterdir())
    assert not list((root / '_uploads').iterdir())
    assert not list((root / 'blobs' / 'v2').iterdir())
    assert (await service.native_usage(quota_owner.user_id))['bytes'] == 0

async def main():
    db = None
    try:
        assert await setup_database()
        await bootstrap_single_user_profile()
        user = get_settings().SINGLE_USER_FIXED_ID
        pool = await get_db_pool()
        service = StorageQuotaService(pool)
        await service.initialize()
        await service.set_user_quota(user, 10)
        quota_owner = NativeQuotaOwner(user, 'native:retention', str((await pool.fetchone('SELECT uuid FROM users WHERE id = ?', user))['uuid']))
        owner = AuthorizedNativeOwner(str(user), quota_owner.owner_key, NativeScopeV1(kind='global'))
        case = os.environ['RETENTION_UPLOAD_CASE']
        db_path = DatabasePaths.get_chacha_db_path(user)
        if case == 'unconfigured_db':
            db_path = Path.cwd() / 'native.sqlite'
        db = CharactersRAGDB(db_path=str(db_path), client_id=str(user), owner_user_id=str(user))
        adapter = NativeChatAssetIO(db, user_id=user)
        cid = db.add_conversation({'character_id': None, 'title': 'Original source'})
        with db.transaction() as conn:
            revision = db.native_forks.read_retention_source_revision(owner, cid, conn=conn)
        content = 'Résumé 😀'.encode()
        if case.startswith('registration_publish_'):
            content = b'reviewed native document\n' * 3000
        if case in {'registration_publish_empty_text', 'registration_publish_empty_pdf', 'registration_reclaim_terminal_empty'}:
            content = b''
        representation, mime, filename = 'document_text_v1', 'text/plain', 'reviewed.txt'
        if case in {'mime', 'registration_publish_empty_pdf'}:
            representation, mime, filename = 'document_original_v1', 'application/pdf', 'source.pdf'
        value = NativeAssetRetentionRequestV1.model_validate({
            'operation_kind': 'native_asset_retention_v1',
            'operation_id': '11111111-1111-4111-8111-111111111111',
            'owner_key': owner.owner_key, 'scope': {'kind': 'global'},
            'source_conversation_id': cid, 'expected_asset_manifest_revision': revision,
            'asset_manifest': [{'reference_id': 'ref-a', 'reference_revision': 'original',
                'asset_id': 'source-asset', 'revision': 'selected', 'representation': representation,
                'role': 'document_context', 'context_enabled': True,
                'hash': hashlib.sha256(content).hexdigest(), 'fidelity_disposition': 'retained'}],
            'request_digest': '0' * 64,
        })
        value = value.model_copy(update={'request_digest': native_asset_retention_request_digest(value)})
        admission = db.capture_chat_write_admission()
        native = AuthnzNativeStorageRepo(pool)
        kwargs = dict(reference_id='ref-a', candidate_id='candidate-one', namespace_id='a'*32,
            upload_id='upload-one', size_bytes=len(content), mime_type=mime,
            quota_owner=quota_owner, quota_service=service)
        if case.startswith('registration_'):
            await exercise_registration(db, adapter, native, owner, value, admission, kwargs, content, case)
            print('RUNTIME_RESULT=' + json.dumps({'case': case}))
            return
        with db.transaction() as conn:
            attempt = db.native_forks.claim_retention_attempt(owner, value, admission=admission, conn=conn)
        if case == 'owner':
            kwargs['quota_owner'] = replace(quota_owner, owner_key='foreign')
        if case == 'wrong_account':
            kwargs['quota_owner'] = replace(quota_owner, user_uuid='old-account-fixture')
        if case == 'legacy_unstamped':
            await service.reserve_native_bytes(quota_owner, 'candidate-one', len(content))
        async def call(upload):
            return await adapter.prepare_retention_upload(owner, value, attempt.generation, upload=upload, **kwargs)
        if case in {'promotion_resolve', 'promotion_reserve'}:
            target = 'resolve_native_reservation' if case == 'promotion_resolve' else 'reserve_native_bytes'
            original = getattr(service, target)
            promoted = False
            async def promote(*args, **kw):
                nonlocal promoted
                receipt = await original(*args, **kw)
                if not promoted:
                    promoted = True
                    second = UploadFile(file=io.BytesIO(content), filename=filename)
                    try:
                        assert (await call(second)).state == 'prepared'
                    finally:
                        await second.close()
                return receipt
            context = patch.object(service, target, promote)
        elif case == 'wrong_account':
            # Model an earlier successful resolve before the account incarnation changed.
            context = patch.object(service, 'resolve_native_reservation', return_value=None)
        elif case == 'lock_order':
            from contextlib import ExitStack
            events = []
            original_workspace = db.native_forks.lock_open_workspace
            original_candidate = db.native_assets._candidate_row
            original_resolve = service.resolve_native_reservation
            original_reserve = service.reserve_native_bytes
            def workspace(*args, **kw):
                events.append('workspace')
                return original_workspace(*args, **kw)
            def candidate(*args, **kw):
                events.append('candidate')
                return original_candidate(*args, **kw)
            async def resolved(*args, **kw):
                receipt = await original_resolve(*args, **kw)
                events.clear()
                return receipt
            async def allocated(*args, **kw):
                assert not db._connection_state().conn.in_transaction
                assert events.index('workspace') < events.index('candidate')
                subject = await native.resolve_original_chat_subject(
                    client_id=admission.client_id, owner_namespace_id=admission.owner_namespace_id,
                )
                assert kw.get('chat_subject') == subject
                return await original_reserve(*args, **kw)
            context = ExitStack()
            context.enter_context(patch.object(db.native_forks, 'lock_open_workspace', workspace))
            context.enter_context(patch.object(db.native_assets, '_candidate_row', candidate))
            context.enter_context(patch.object(service, 'resolve_native_reservation', resolved))
            context.enter_context(patch.object(service, 'reserve_native_bytes', allocated))
        elif case in {'after_quota', 'after_upload'}:
            target = 'reserve_quota' if case == 'after_quota' else 'prepare_upload'
            original = getattr(adapter, target)
            async def changed(*args, **kw):
                result = await original(*args, **kw)
                assert not db._connection_state().conn.in_transaction
                db.add_message({'conversation_id': cid, 'sender': 'user', 'content': 'Changed'})
                return result
            context = patch.object(adapter, target, changed)
        else:
            from contextlib import nullcontext
            context = nullcontext()
        refused = False
        class ObservedUpload(UploadFile):
            async def read(self, *args):
                assert case not in {'unconfigured_db', 'wrong_account', 'legacy_unstamped'}
                if case == 'lock_order':
                    assert not db._connection_state().conn.in_transaction
                    subject = await native.resolve_original_chat_subject(
                        client_id=admission.client_id, owner_namespace_id=admission.owner_namespace_id,
                    )
                    stamped = await pool.fetchval(
                        'SELECT original_quota_json FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?',
                        user, 'candidate-one',
                    )
                    assert stamped == original_quota_json(
                        subject.owner_namespace_id, subject.user_pool_id, (subject.user_pool_id,),
                    )
                return await super().read(*args)
        with context:
            upload = ObservedUpload(file=io.BytesIO(b'x' * len(content) if case == 'hash' else content), filename=filename)
            try:
                if case == 'nested':
                    with db.transaction():
                        await call(upload)
                else:
                    result = await call(upload)
            except (ValueError, ConflictError, NativeQuotaConflictError) as exc:
                refused = True
                if case == 'success':
                    import traceback
                    print('RUNTIME_RESULT=' + json.dumps({'unexpected_refusal': type(exc).__name__,
                        'source': ':'.join([Path(traceback.extract_tb(exc.__traceback__)[-1].filename).name, str(traceback.extract_tb(exc.__traceback__)[-1].lineno), traceback.extract_tb(exc.__traceback__)[-1].name])}))
                    return
            finally:
                await upload.close()
        row = db.execute_query('SELECT * FROM native_chat_asset_candidates WHERE candidate_id = ?', ('candidate-one',)).fetchone()
        charged = (await service.native_usage(user))['bytes']
        if case == 'after_quota':
            assert row['state'] == 'reserved' and row['storage_key'] is None
            root = DatabasePaths.resolve_user_base_directory(user) / 'chat_assets'
            assert not root.exists() or not any(root.rglob('*.part'))
        if case == 'after_upload':
            assert row['state'] == 'prepared'
            assert (DatabasePaths.resolve_user_base_directory(user) / 'chat_assets' / row['storage_key']).read_bytes() == content
        exact = False
        replay = False
        if case in {'success', 'missing_receipt', 'released', 'promotion_resolve', 'promotion_reserve', 'lock_order'}:
            assert not refused and result.state == 'prepared'
            exact = (DatabasePaths.resolve_user_base_directory(user) / 'chat_assets' / row['storage_key']).read_bytes() == content
            class ForbiddenUpload:
                filename = 'reviewed.txt'
                async def read(self, *args):
                    raise AssertionError('prepared replay consumed upload')
            before = dict(row)
            if case in {'missing_receipt', 'released'}:
                if case == 'released':
                    await service.release_native_bytes(quota_owner, 'candidate-one')
                    charged = (await service.native_usage(user))['bytes']
                from contextlib import nullcontext
                missing = patch.object(service, 'resolve_native_reservation', return_value=None) if case == 'missing_receipt' else nullcontext()
                with missing, patch.object(service, 'reserve_native_bytes', side_effect=AssertionError('prepared replay allocated missing authority')):
                    try:
                        await call(ForbiddenUpload())
                    except ValueError:
                        refused = True
                assert refused
                again = None
            else:
                again = await call(ForbiddenUpload())
            assert dict(db.execute_query('SELECT * FROM native_chat_asset_candidates WHERE candidate_id = ?', ('candidate-one',)).fetchone()) == before
            replay = again == result
            assert (await service.native_usage(user))['bytes'] == (0 if case == 'released' else len(content))
        claims = db.execute_query('SELECT COUNT(*) FROM native_chat_asset_claims').fetchone()[0]
        if case in {'unconfigured_db', 'wrong_account'}:
            assert row['state'] == 'reserved' and row['storage_key'] is None
            namespace = await pool.fetchval(
                "SELECT chat_owner_namespace_id FROM native_storage_pools WHERE kind='user' AND user_id=?",
                user,
            )
            assert namespace is None
        elif case == 'legacy_unstamped':
            assert row['state'] == 'reserved' and row['storage_key'] is None
            legacy = await pool.fetchone(
                'SELECT original_quota_json,state FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?',
                user, 'candidate-one',
            )
            assert dict(legacy) == {'original_quota_json': None, 'state': 'active'}
        elif row is not None:
            with db.transaction() as conn:
                conn.execute('UPDATE native_chat_operations SET lease_expires_at = ?', ((datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(),))
            await adapter.reclaim_quota(owner, value.operation_kind, value.operation_id, value.request_digest, 'candidate-one', quota_service=service)
        final_charge = (await service.native_usage(user))['bytes']
        print('RUNTIME_RESULT=' + json.dumps({'refused': refused, 'exact': exact, 'replay': replay,
            'charged': charged == len(content), 'candidate': row is not None, 'claims': claims, 'clean': final_charge == 0}))
    finally:
        if db is not None:
            db.close_connection()
        await reset_db_pool()
try:
    asyncio.run(main())
except Exception as exc:
    import traceback
    failures = []
    error = exc
    for _ in range(5):
        if error is None:
            break
        frames = traceback.extract_tb(error.__traceback__)
        failures.append({
            'type': type(error).__name__,
            'frames': [f'{Path(frame.filename).name}:{frame.lineno}:{frame.name}' for frame in frames[-4:]],
        })
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    print('RUNTIME_RESULT=' + json.dumps({'failures': failures}))
"""


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "case",
    [
        "success",
        "hash",
        "mime",
        "owner",
        "nested",
        "after_quota",
        "after_upload",
        "missing_receipt",
        "released",
        "promotion_resolve",
        "promotion_reserve",
        "lock_order",
        "unconfigured_db",
        "wrong_account",
        "legacy_unstamped",
    ],
)
def test_retention_upload_uses_real_authority_and_exact_reviewed_source(tmp_path, request, backend, case):
    success = case in {"success", "promotion_resolve", "promotion_reserve", "lock_order"}
    exact = success or case in {"missing_receipt", "released"}
    candidate = case not in {"owner", "nested"}
    assert _run_retention_runtime(tmp_path, request, backend, case) == {
        "refused": not success,
        "exact": exact,
        "replay": success,
        "charged": candidate and case not in {"released", "unconfigured_db", "wrong_account"},
        "candidate": candidate,
        "claims": 0,
        "clean": case != "legacy_unstamped",
    }


def _run_retention_runtime(tmp_path, request, backend, case):
    if backend == "postgres":
        _client, name = request.getfixturevalue("isolated_test_environment")
        database_url = os.environ["DATABASE_URL"]
        assert urlparse(database_url).path.lstrip("/") == name
    else:
        database_url = f"sqlite:///{tmp_path / 'users.db'}"
    env = _runtime_env(tmp_path, database_url, backend=backend)
    env.update(
        USAGE_QUOTAS_ENABLED="1",
        RETENTION_UPLOAD_CASE=case,
        USER_DB_BASE_DIR=str(tmp_path / "owned-user-db"),
        USER_DATA_BASE_PATH=str(tmp_path / "user-data"),
    )
    return _run_runtime(tmp_path, env, SCRIPT)


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "case", (
        "registration_missing", "registration_ready", "registration_legacy", "registration_rollback",
        "registration_inventory_unknown", "registration_interrupted", "registration_root_lost",
        "registration_changed_after_intent", "registration_changed_after_seal",
    ),
)
def test_retention_registration_freezes_ready_root_before_legacy_io(tmp_path, request, backend, case):
    if case != "registration_missing" and sys.platform != "darwin":
        pytest.skip("native root physical qualification covers local Darwin APFS")
    assert _run_retention_runtime(tmp_path, request, backend, case) == {"case": case}


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "darwin", reason="native root qualification covers local Darwin APFS")
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("case", (
    "registration_seal_success", "registration_seal_lost_quota", "registration_seal_lost_commit",
    "registration_seal_wrong_host", "registration_seal_expired", "registration_seal_replaced",
    "registration_seal_released", "registration_seal_verification_expired",
    "registration_seal_lazy_service", "registration_seal_filename_bound", "registration_seal_incomplete",
))
def test_retention_seal_binds_original_quota_and_filesystem(tmp_path, request, backend, case):
    assert _run_retention_runtime(tmp_path, request, backend, case) == {"case": case}


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "darwin", reason="native root qualification covers local Darwin APFS")
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("case", (
    "registration_publish_success", "registration_publish_bad_payload",
    "registration_publish_released", "registration_publish_lost_ack",
    "registration_publish_stale", "registration_publish_replaced",
    "registration_publish_block_survives_seal", "registration_publish_cancelled",
    "registration_publish_cancelled_admission",
    "registration_publish_empty_text", "registration_publish_empty_pdf",
))
def test_registered_retention_publishes_only_original_allocated_bytes(tmp_path, request, backend, case):
    assert _run_retention_runtime(tmp_path, request, backend, case) == {"case": case}


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "darwin", reason="native root qualification covers local Darwin APFS")
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("case", (
    "registration_reclaim_complete", "registration_reclaim_closed",
    "registration_reclaim_foreign_file", "registration_reclaim_missing_allocation",
    "registration_reclaim_lost_removal", "registration_reclaim_lost_release",
    "registration_reclaim_concurrent",
))
def test_registered_retention_reclaims_only_original_verified_bytes(tmp_path, request, backend, case):
    assert _run_retention_runtime(tmp_path, request, backend, case) == {"case": case}


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "darwin", reason="native root qualification covers local Darwin APFS")
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("case", (
    "registration_reclaim_terminal_complete", "registration_reclaim_terminal_empty",
    "registration_reclaim_terminal_foreign", "registration_reclaim_terminal_lost_physical_ack",
    "registration_reclaim_terminal_lost_quota_ack", "registration_reclaim_terminal_missing_quota",
    "registration_reclaim_terminal_concurrent", "registration_reclaim_terminal_changed_after_quota",
))
def test_registered_retention_erases_only_settled_metadata(tmp_path, request, backend, case):
    assert _run_retention_runtime(tmp_path, request, backend, case) == {"case": case}
