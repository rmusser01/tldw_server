'use client';

import { createContext, FormEvent, ReactNode, useCallback, useContext, useState } from 'react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { useConfirmationFocus } from './use-confirmation-focus';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { cn } from '@/lib/utils';

const REASON_MIN_LENGTH = 8;
const PASSWORD_MIN_LENGTH = 8;

export interface PrivilegedActionOptions {
  title: string;
  message: string;
  confirmText?: string;
  cancelText?: string;
  confirmVariant?: 'default' | 'destructive';
  requirePassword?: boolean;
  confirmationOnly?: boolean;
  requiredConfirmationText?: string;
  confirmationLabel?: string;
  reasonMaxLength?: number;
}

export interface PrivilegedActionResult {
  reason: string;
  adminPassword: string;
}

interface PrivilegedActionContextType {
  prompt: (options: PrivilegedActionOptions) => Promise<PrivilegedActionResult | null>;
}

const PrivilegedActionContext = createContext<PrivilegedActionContextType | null>(null);

export function usePrivilegedActionDialog() {
  const context = useContext(PrivilegedActionContext);
  if (!context) {
    throw new Error('usePrivilegedActionDialog must be used within a PrivilegedActionDialogProvider');
  }
  return context.prompt;
}

interface ProviderProps {
  children: ReactNode;
}

export function PrivilegedActionDialogProvider({ children }: ProviderProps) {
  const { capture, restore } = useConfirmationFocus();
  const [isOpen, setIsOpen] = useState(false);
  const [options, setOptions] = useState<PrivilegedActionOptions | null>(null);
  const [reason, setReason] = useState('');
  const [adminPassword, setAdminPassword] = useState('');
  const [confirmationText, setConfirmationText] = useState('');
  const [resolveRef, setResolveRef] = useState<((value: PrivilegedActionResult | null) => void) | null>(null);

  const closeDialog = useCallback((value: PrivilegedActionResult | null) => {
    setIsOpen(false);
    setReason('');
    setAdminPassword('');
    setConfirmationText('');
    resolveRef?.(value);
    setResolveRef(null);
  }, [resolveRef]);

  const prompt = useCallback((nextOptions: PrivilegedActionOptions) => {
    capture();
    setOptions(nextOptions);
    setReason('');
    setAdminPassword('');
    setConfirmationText('');
    setIsOpen(true);

    return new Promise<PrivilegedActionResult | null>((resolve) => {
      setResolveRef(() => resolve);
    });
  }, [capture]);

  const confirmationOnly = options?.confirmationOnly ?? false;
  const requiresPassword = !confirmationOnly && (options?.requirePassword ?? true);
  const requiredConfirmation = options?.requiredConfirmationText?.trim() ?? '';
  const requiresTypedConfirmation = requiredConfirmation.length > 0;
  const reasonMaxLength = options?.reasonMaxLength;

  const trimmedReason = reason.trim();
  const trimmedPassword = adminPassword.trim();
  const trimmedConfirmation = confirmationText.trim();
  const reasonExceedsMax = reasonMaxLength !== undefined && trimmedReason.length > reasonMaxLength;

  const missingRequirements: string[] = [];
  if (!confirmationOnly) {
    if (trimmedReason.length < REASON_MIN_LENGTH) {
      missingRequirements.push(`Enter a reason (${REASON_MIN_LENGTH}+ characters).`);
    } else if (reasonExceedsMax) {
      missingRequirements.push(`Shorten reason to ${reasonMaxLength} characters or fewer.`);
    }
    if (requiresPassword && trimmedPassword.length < PASSWORD_MIN_LENGTH) {
      missingRequirements.push(`Enter current password (${PASSWORD_MIN_LENGTH}+ characters).`);
    }
  }
  if (requiresTypedConfirmation && trimmedConfirmation !== requiredConfirmation) {
    missingRequirements.push(`Type "${requiredConfirmation}" to confirm.`);
  }

  const canSubmit = missingRequirements.length === 0;
  const showRequirementsSummary = !confirmationOnly || requiresTypedConfirmation;
  const requirementsId = 'privileged-action-requirements';

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) return;
    closeDialog({ reason: trimmedReason, adminPassword: trimmedPassword });
  };

  return (
    <PrivilegedActionContext.Provider value={{ prompt }}>
      {children}

      <Dialog open={isOpen} onOpenChange={(open) => !open && closeDialog(null)}>
        <DialogContent className="sm:max-w-lg" onCloseAutoFocus={restore}>
          <DialogHeader>
            <DialogTitle>{options?.title || 'Privileged action'}</DialogTitle>
            <DialogDescription>{options?.message}</DialogDescription>
          </DialogHeader>

          <form onSubmit={handleSubmit} className="space-y-4">
            {(!confirmationOnly || requiresTypedConfirmation) && (
              <div className="space-y-4">
                {!confirmationOnly && (
                  <>
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <Label htmlFor="privileged-action-reason">Reason</Label>
                        <span
                          className={cn(
                            'text-xs tabular-nums',
                            reasonExceedsMax
                              ? 'text-red-700 dark:text-red-400'
                              : trimmedReason.length >= REASON_MIN_LENGTH
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-muted-foreground'
                          )}
                        >
                          {trimmedReason.length} / {REASON_MIN_LENGTH} characters minimum
                          {reasonMaxLength !== undefined ? ` (max ${reasonMaxLength})` : ''}
                        </span>
                      </div>
                      <textarea
                        id="privileged-action-reason"
                        className="min-h-24 w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
                        value={reason}
                        onChange={(event) => setReason(event.target.value)}
                        placeholder="Describe why this action is necessary"
                      />
                      <p className="text-xs text-muted-foreground">
                        Required for auditability. Use at least {REASON_MIN_LENGTH} characters.
                      </p>
                    </div>

                    {requiresPassword ? (
                      <div className="space-y-2">
                        <Label htmlFor="privileged-action-password">Current password</Label>
                        <Input
                          id="privileged-action-password"
                          type="password"
                          value={adminPassword}
                          onChange={(event) => setAdminPassword(event.target.value)}
                          placeholder="Re-enter your password"
                          autoComplete="current-password"
                        />
                        <p className="text-xs text-muted-foreground">
                          Required to reauthenticate before this high-risk action.
                        </p>
                      </div>
                    ) : (
                      <p className="text-xs text-muted-foreground">
                        This action requires an operator reason.
                      </p>
                    )}
                  </>
                )}

                {requiresTypedConfirmation && (
                  <div className="space-y-2">
                    <Label htmlFor="privileged-action-confirmation">
                      {options?.confirmationLabel || `Type ${requiredConfirmation} to confirm`}
                    </Label>
                    <Input
                      id="privileged-action-confirmation"
                      type="text"
                      value={confirmationText}
                      onChange={(event) => setConfirmationText(event.target.value)}
                      placeholder={requiredConfirmation}
                      autoComplete="off"
                      spellCheck={false}
                    />
                  </div>
                )}
              </div>
            )}

            {showRequirementsSummary && (
              <p
                id={requirementsId}
                className={cn(
                  'text-xs',
                  canSubmit ? 'sr-only' : 'text-muted-foreground'
                )}
                aria-live="polite"
              >
                {canSubmit
                  ? 'All confirmation requirements satisfied.'
                  : `To enable confirmation: ${missingRequirements.join(' ')}`}
              </p>
            )}

            <DialogFooter className="gap-2 sm:gap-0">
              <Button type="button" variant="outline" onClick={() => closeDialog(null)}>
                {options?.cancelText || 'Cancel'}
              </Button>
              <Button
                type="submit"
                variant={options?.confirmVariant ?? 'default'}
                disabled={!canSubmit}
                aria-describedby={showRequirementsSummary ? requirementsId : undefined}
              >
                {options?.confirmText || 'Confirm'}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </PrivilegedActionContext.Provider>
  );
}
