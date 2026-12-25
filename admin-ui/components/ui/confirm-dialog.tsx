'use client';

import { useState, createContext, useContext, ReactNode, useCallback } from 'react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { useConfirmationFocus } from './use-confirmation-focus';
import type { ButtonProps } from '@/components/ui/button';
import { AlertTriangle, Trash2, RefreshCw, UserMinus, Key } from 'lucide-react';

type ConfirmVariant = 'danger' | 'warning' | 'default';
type ButtonVariant = NonNullable<ButtonProps['variant']>;

const WARNING_BUTTON_CLASS =
  'border-amber-700 bg-amber-700 text-white hover:bg-amber-800 hover:text-white shadow-md hover:shadow-lg dark:border-amber-400 dark:bg-amber-500 dark:text-slate-950 dark:hover:bg-amber-400 dark:hover:text-slate-950';

export interface ConfirmOptions {
  title: string;
  message: string;
  confirmText?: string;
  cancelText?: string;
  variant?: ConfirmVariant;
  icon?: 'delete' | 'warning' | 'rotate' | 'remove-user' | 'key';
  onConfirm?: () => Promise<void> | void;
  loadingText?: string;
}

interface ConfirmContextType {
  confirm: (options: ConfirmOptions) => Promise<boolean>;
}

const ConfirmContext = createContext<ConfirmContextType | null>(null);

export function useConfirm() {
  const context = useContext(ConfirmContext);
  if (!context) {
    throw new Error('useConfirm must be used within a ConfirmProvider');
  }
  return context.confirm;
}

interface ConfirmProviderProps {
  children: ReactNode;
}

export function ConfirmProvider({ children }: ConfirmProviderProps) {
  const { capture, restore } = useConfirmationFocus();
  const [isOpen, setIsOpen] = useState(false);
  const [options, setOptions] = useState<ConfirmOptions | null>(null);
  const [resolveRef, setResolveRef] = useState<((value: boolean) => void) | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const confirm = useCallback((opts: ConfirmOptions): Promise<boolean> => {
    capture();
    setOptions(opts);
    setSubmitting(false);
    setSubmitError(null);
    setIsOpen(true);

    return new Promise<boolean>((resolve) => {
      setResolveRef(() => resolve);
    });
  }, [capture]);

  const handleConfirm = async () => {
    if (submitting) return;
    if (!options?.onConfirm) {
      setIsOpen(false);
      setSubmitError(null);
      resolveRef?.(true);
      setResolveRef(null);
      return;
    }

    setSubmitting(true);
    setSubmitError(null);
    try {
      await options.onConfirm();
      setSubmitting(false);
      setIsOpen(false);
      resolveRef?.(true);
      setResolveRef(null);
    } catch (error) {
      setSubmitting(false);
      setSubmitError(
        error instanceof Error && error.message.trim()
          ? error.message
          : typeof error === 'string' && error.trim()
            ? error
            : 'Action failed. Please try again.'
      );
    }
  };

  const handleCancel = () => {
    if (submitting) return;
    setIsOpen(false);
    setSubmitError(null);
    resolveRef?.(false);
    setResolveRef(null);
  };

  const getIcon = () => {
    if (!options?.icon) return null;

    const iconClass = 'h-6 w-6';
    switch (options.icon) {
      case 'delete':
        return <Trash2 className={`${iconClass} text-destructive`} />;
      case 'warning':
        return <AlertTriangle className={`${iconClass} text-amber-600 dark:text-amber-400`} />;
      case 'rotate':
        return <RefreshCw className={`${iconClass} text-primary`} />;
      case 'remove-user':
        return <UserMinus className={`${iconClass} text-destructive`} />;
      case 'key':
        return <Key className={`${iconClass} text-primary`} />;
      default:
        return null;
    }
  };

  const getButtonVariant = (): ButtonVariant => {
    switch (options?.variant) {
      case 'danger':
        return 'destructive';
      case 'warning':
        return 'outline';
      default:
        return 'default';
    }
  };

  return (
    <ConfirmContext.Provider value={{ confirm }}>
      {children}

      <Dialog open={isOpen} onOpenChange={(open) => { if (!open) handleCancel(); }}>
        <DialogContent
          className="sm:max-w-md"
          onCloseAutoFocus={restore}
          onEscapeKeyDown={(event) => {
            if (submitting) event.preventDefault();
          }}
          onPointerDownOutside={(event) => {
            if (submitting) event.preventDefault();
          }}
        >
          <DialogHeader>
            <div className="flex items-center gap-3">
              {getIcon()}
              <DialogTitle>{options?.title || 'Confirm'}</DialogTitle>
            </div>
            <DialogDescription className="pt-2">
              {options?.message}
            </DialogDescription>
          </DialogHeader>
          {submitError && (
            <Alert
              variant="destructive"
              className="border-red-300 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-200"
            >
              <AlertDescription>{submitError}</AlertDescription>
            </Alert>
          )}
          <DialogFooter className="gap-2 sm:gap-0">
            <Button variant="outline" onClick={handleCancel} disabled={submitting}>
              {options?.cancelText || 'Cancel'}
            </Button>
            <Button
              variant={getButtonVariant()}
              className={options?.variant === 'warning' ? WARNING_BUTTON_CLASS : undefined}
              onClick={handleConfirm}
              loading={submitting}
              loadingText={options?.loadingText}
            >
              {options?.confirmText || 'Confirm'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </ConfirmContext.Provider>
  );
}

// Note: The deprecated ConfirmDialog component has been removed.
// All consumers have been migrated to useConfirm() via ConfirmProvider.
