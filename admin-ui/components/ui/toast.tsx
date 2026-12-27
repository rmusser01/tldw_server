'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { X, CheckCircle, AlertCircle, AlertTriangle, Info } from 'lucide-react';
import { cn } from '@/lib/utils';

export type ToastType = 'success' | 'error' | 'warning' | 'info';

export interface ToastAction {
  label: string;
  onClick: () => void;
}

export interface ToastOptions {
  duration?: number;
  action?: ToastAction;
}

export interface Toast {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
  duration?: number;
  action?: ToastAction;
}

export interface ToastContextType {
  toasts: Toast[];
  addToast: (toast: Omit<Toast, 'id'>) => void;
  removeToast: (id: string) => void;
  success: (title: string, message?: string, options?: ToastOptions) => void;
  error: (title: string, message?: string, options?: ToastOptions) => void;
  warning: (title: string, message?: string, options?: ToastOptions) => void;
  info: (title: string, message?: string, options?: ToastOptions) => void;
}

const MAX_TOASTS = 4;

const DEFAULT_DURATIONS: Record<ToastType, number> = {
  error: 0,
  warning: 0,
  success: 5000,
  info: 5000,
};

let nextToastId = 0;

const ToastContext = createContext<ToastContextType | null>(null);

export function useToast() {
  const context = useContext(ToastContext);
  if (!context) {
    throw new Error('useToast must be used within a ToastProvider');
  }
  return context;
}

interface ToastProviderProps {
  children: ReactNode;
}

export function ToastProvider({ children }: ToastProviderProps) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const timeoutsRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  const removeToast = useCallback((id: string) => {
    const timer = timeoutsRef.current.get(id);
    if (timer !== undefined) {
      clearTimeout(timer);
      timeoutsRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((toast) => toast.id !== id));
  }, []);

  useEffect(() => {
    const activeIds = new Set(toasts.map((toast) => toast.id));
    for (const [id, timer] of timeoutsRef.current.entries()) {
      if (!activeIds.has(id)) {
        clearTimeout(timer);
        timeoutsRef.current.delete(id);
      }
    }
  }, [toasts]);

  useEffect(() => {
    const timeouts = timeoutsRef.current;
    return () => {
      for (const timer of timeouts.values()) {
        clearTimeout(timer);
      }
      timeouts.clear();
    };
  }, []);

  const addToast = useCallback(
    (toast: Omit<Toast, 'id'>) => {
      const id = `toast-${++nextToastId}`;
      const duration = toast.duration ?? DEFAULT_DURATIONS[toast.type];
      const newToast: Toast = { ...toast, id, duration };

      setToasts((prev) => {
        if (prev.length < MAX_TOASTS) {
          return [...prev, newToast];
        }
        const evictIndex = prev.findIndex((item) => (item.duration ?? 0) > 0);
        const indexToRemove = evictIndex !== -1 ? evictIndex : 0;
        const remaining = prev.filter((_, idx) => idx !== indexToRemove);
        return [...remaining, newToast];
      });

      if (duration > 0) {
        const timer = setTimeout(() => {
          removeToast(id);
        }, duration);
        timeoutsRef.current.set(id, timer);
      }
    },
    [removeToast]
  );

  const success = useCallback(
    (title: string, message?: string, options?: ToastOptions) => {
      addToast({ type: 'success', title, message, ...options });
    },
    [addToast]
  );

  const error = useCallback(
    (title: string, message?: string, options?: ToastOptions) => {
      addToast({ type: 'error', title, message, ...options });
    },
    [addToast]
  );

  const warning = useCallback(
    (title: string, message?: string, options?: ToastOptions) => {
      addToast({ type: 'warning', title, message, ...options });
    },
    [addToast]
  );

  const info = useCallback(
    (title: string, message?: string, options?: ToastOptions) => {
      addToast({ type: 'info', title, message, ...options });
    },
    [addToast]
  );

  const value = useMemo(
    () => ({ toasts, addToast, removeToast, success, error, warning, info }),
    [toasts, addToast, removeToast, success, error, warning, info]
  );

  return (
    <ToastContext.Provider value={value}>
      {children}
      <ToastContainer toasts={toasts} removeToast={removeToast} />
    </ToastContext.Provider>
  );
}

interface ToastContainerProps {
  toasts: Toast[];
  removeToast: (id: string) => void;
}

function ToastContainer({ toasts, removeToast }: ToastContainerProps) {
  const assertiveToasts = toasts.filter(
    (toast) => toast.type === 'error' || toast.type === 'warning'
  );
  const politeToasts = toasts.filter(
    (toast) => toast.type === 'success' || toast.type === 'info'
  );

  return (
    <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm pointer-events-none">
      <div
        className="flex flex-col gap-2"
        aria-live="assertive"
        aria-relevant="additions"
      >
        {assertiveToasts.map((toast) => (
          <ToastItem
            key={toast.id}
            toast={toast}
            role="alert"
            onClose={() => removeToast(toast.id)}
          />
        ))}
      </div>
      <div
        className="flex flex-col gap-2"
        aria-live="polite"
        aria-relevant="additions"
      >
        {politeToasts.map((toast) => (
          <ToastItem
            key={toast.id}
            toast={toast}
            role="status"
            onClose={() => removeToast(toast.id)}
          />
        ))}
      </div>
    </div>
  );
}

interface ToastItemProps {
  toast: Toast;
  role: 'alert' | 'status';
  onClose: () => void;
}

const TOAST_ICONS = {
  success: CheckCircle,
  error: AlertCircle,
  warning: AlertTriangle,
  info: Info,
};

const TOAST_STYLES: Record<ToastType, string> = {
  success:
    'bg-emerald-50 border-emerald-200 text-emerald-900 dark:bg-emerald-950 dark:border-emerald-800 dark:text-emerald-100',
  error:
    'bg-red-50 border-red-200 text-red-900 dark:bg-red-950 dark:border-red-800 dark:text-red-100',
  warning:
    'bg-amber-50 border-amber-200 text-amber-900 dark:bg-amber-950 dark:border-amber-800 dark:text-amber-100',
  info:
    'bg-blue-50 border-blue-200 text-blue-900 dark:bg-blue-950 dark:border-blue-800 dark:text-blue-100',
};

const TOAST_ICON_STYLES: Record<ToastType, string> = {
  success: 'text-emerald-700 dark:text-emerald-400',
  error: 'text-red-700 dark:text-red-400',
  warning: 'text-amber-800 dark:text-amber-300',
  info: 'text-blue-700 dark:text-blue-400',
};

function ToastItem({ toast, role, onClose }: ToastItemProps) {
  const Icon = TOAST_ICONS[toast.type];

  return (
    <div
      className={cn(
        'pointer-events-auto flex items-start gap-3 p-4 rounded-lg border shadow-lg animate-in slide-in-from-right-full duration-300',
        TOAST_STYLES[toast.type]
      )}
      role={role}
    >
      <Icon
        className={cn('h-5 w-5 flex-shrink-0 mt-0.5', TOAST_ICON_STYLES[toast.type])}
        aria-hidden="true"
      />
      <div className="flex-1 min-w-0">
        <p className="font-medium text-sm">{toast.title}</p>
        {toast.message && (
          <p className="text-sm opacity-90 mt-1">{toast.message}</p>
        )}
        {toast.action && (
          <div className="mt-2">
            <button
              type="button"
              onClick={toast.action.onClick}
              className="px-2.5 py-1 text-xs font-medium rounded border border-current/25 hover:bg-black/5 dark:hover:bg-white/10 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-current focus-visible:ring-offset-1"
            >
              {toast.action.label}
            </button>
          </div>
        )}
      </div>
      <button
        type="button"
        onClick={onClose}
        className="flex-shrink-0 p-1 rounded hover:bg-black/10 dark:hover:bg-white/10 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-current"
        aria-label="Close"
      >
        <X className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  );
}

export default ToastProvider;
