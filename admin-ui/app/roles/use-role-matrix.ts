'use client';

import { useEffect, useState } from 'react';
import { api } from '@/lib/api-client';
import type { RolePermissionMatrixPage } from '@/types';

export const MATRIX_PAGE_SIZE = 100;
type MatrixPage = Pick<RolePermissionMatrixPage, 'roles' | 'permissions' | 'total_roles'> & {
  byRole: Record<number, Set<number>>;
};

export function useRoleMatrix() {
  const [page, setPage] = useState(1);
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{ page: number; revision: number; data?: MatrixPage; error?: string }>();
  useEffect(() => {
    let current = true;
    async function read() {
      try {
        const payload = await api.getRoleMatrixPage(page, MATRIX_PAGE_SIZE);
        if (!Array.isArray(payload?.roles) || !Array.isArray(payload.permissions)
          || !Array.isArray(payload.grants) || !Number.isInteger(payload.total_roles)) {
          throw new Error('Incomplete matrix response');
        }
        const byRole: MatrixPage['byRole'] = {};
        payload.roles.forEach(role => { byRole[role.id] = new Set(); });
        payload.grants.forEach(grant => { byRole[grant.role_id]?.add(grant.permission_id); });
        if (current) setResult({ page, revision, data: { ...payload, byRole } });
      } catch (error) {
        if (current) setResult({ page, revision, error: `Permission matrix unavailable. ${error instanceof Error ? error.message : 'Request failed'}` });
      }
    }
    void read();
    return () => { current = false; };
  }, [page, revision]);

  function recordGrant(roleId: number, permissionId: number, granted: boolean) {
    setResult(previous => {
      if (previous?.page !== page || previous.revision !== revision || !previous.data) return previous;
      const grants = new Set(previous.data.byRole[roleId]);
      if (granted) grants.add(permissionId);
      else grants.delete(permissionId);
      return { ...previous, data: { ...previous.data, byRole: { ...previous.data.byRole, [roleId]: grants } } };
    });
  }

  const active = result?.page === page && result.revision === revision ? result : undefined;
  return { page, setPage, data: active?.data, error: active?.error, loading: !active, refresh: () => setRevision(n => n + 1), recordGrant };
}
