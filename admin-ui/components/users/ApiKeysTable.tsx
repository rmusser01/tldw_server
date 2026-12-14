import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { RotateCw, Trash2 } from 'lucide-react';
import { ApiKey } from '@/types';
import { formatDate } from '@/lib/format';
import { resolveUnifiedApiKeyStatus } from '@/lib/api-keys-hub';

type ApiKeysTableProps = {
  apiKeys: ApiKey[];
  onRotate: (keyId: string) => void;
  onRevoke: (keyId: string, keyName: string) => void;
};

const isExpired = (expiresAt?: string) => {
  if (!expiresAt) return false;
  return new Date(expiresAt) < new Date();
};

export const ApiKeysTable = ({ apiKeys, onRotate, onRevoke }: ApiKeysTableProps) => {
  if (apiKeys.length === 0) {
    return (
      <div className="text-center text-muted-foreground py-8">
        No API keys found. Create one to get started.
      </div>
    );
  }

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Name</TableHead>
          <TableHead>Key Prefix</TableHead>
          <TableHead>Scope</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>Created</TableHead>
          <TableHead>Expires</TableHead>
          <TableHead>Last Used</TableHead>
          <TableHead className="text-right">Actions</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {apiKeys.map((key) => {
          const status = resolveUnifiedApiKeyStatus(key.revoked_at ? 'revoked' : key.status, key.expires_at, key.suspended_at);
          const isActive = status === 'active';

          return (
            <TableRow key={key.id} className={!isActive ? 'opacity-60' : ''}>
              <TableCell className="font-medium">{key.name || '-'}</TableCell>
              <TableCell>
                <code className="bg-muted px-2 py-1 rounded text-sm">
                  {key.key_prefix}...
                </code>
              </TableCell>
              <TableCell>
                <Badge variant="outline">{key.scope}</Badge>
              </TableCell>
              <TableCell>
                <Badge variant={isActive ? 'default' : status === 'revoked' ? 'destructive' : 'secondary'}>{status[0].toUpperCase() + status.slice(1)}</Badge>
              </TableCell>
              <TableCell className="text-sm">{formatDate(key.created_at, { fallback: '-' })}</TableCell>
              <TableCell className="text-sm">
                {key.expires_at ? (
                  <span className={isExpired(key.expires_at) ? 'text-red-500' : ''}>
                    {formatDate(key.expires_at, { fallback: '-' })}
                  </span>
                ) : (
                  'Never'
                )}
              </TableCell>
              <TableCell className="text-sm text-muted-foreground">
                {formatDate(key.last_used_at, { fallback: '-' })}
              </TableCell>
              <TableCell className="text-right">
                <div className="flex justify-end gap-1">
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => onRotate(key.id)}
                    disabled={!isActive}
                    title="Rotate key"
                  >
                    <RotateCw className="h-4 w-4" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => onRevoke(key.id, key.name || '')}
                    disabled={!isActive && status !== 'suspended'}
                    title="Revoke key"
                  >
                    <Trash2 className="h-4 w-4 text-red-500" />
                  </Button>
                </div>
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
};
