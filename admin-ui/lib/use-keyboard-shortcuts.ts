'use client';

import { useEffect, useCallback, useMemo, useRef, useState } from 'react';
import { useRouter } from 'next/navigation';
import { requestSensitiveNavigation } from './use-sensitive-navigation-guard';

interface ShortcutConfig {
  key: string;
  displayKey?: string;
  helpOnly?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
  altKey?: boolean;
  action: () => void;
  description: string;
  category: string;
}

export const SHORTCUTS_HELP_EVENT = 'admin:shortcuts:open';
export const CHORD_TIMEOUT_MS = 2000;

export const NAVIGATION_SHORTCUT_CHORDS: Record<string, string> = {
  '/': 'G H',
  '/users': 'G U',
  '/organizations': 'G O',
  '/teams': 'G T',
  '/roles': 'G R',
  '/audit': 'G A',
  '/monitoring': 'G M',
  '/providers': 'G P',
  '/config': 'G C',
  '/security': 'G S',
  '/budgets': 'G B',
  '/jobs': 'G J',
  '/incidents': 'G I',
  '/data-ops': 'G D',
  '/api-keys': 'G K',
  '/logs': 'G L',
};

export function openShortcutsHelp(): void {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent(SHORTCUTS_HELP_EVENT));
}

// Global keyboard shortcuts
export function useKeyboardShortcuts() {
  const router = useRouter();
  const [isHelpOpen, setIsHelpOpen] = useState(false);
  const navigate = useCallback((path: string) => {
    if (requestSensitiveNavigation(path)) router.push(path);
  }, [router]);

  // Define shortcuts
  const shortcuts = useMemo<ShortcutConfig[]>(() => ([
    // Navigation shortcuts (g + key pattern)
    {
      key: 'g h',
      action: () => navigate('/'),
      description: 'Go to Dashboard',
      category: 'Navigation',
    },
    {
      key: 'g u',
      action: () => navigate('/users'),
      description: 'Go to Users',
      category: 'Navigation',
    },
    {
      key: 'g o',
      action: () => navigate('/organizations'),
      description: 'Go to Organizations',
      category: 'Navigation',
    },
    {
      key: 'g t',
      action: () => navigate('/teams'),
      description: 'Go to Teams',
      category: 'Navigation',
    },
    {
      key: 'g r',
      action: () => navigate('/roles'),
      description: 'Go to Roles',
      category: 'Navigation',
    },
    {
      key: 'g a',
      action: () => navigate('/audit'),
      description: 'Go to Audit Logs',
      category: 'Navigation',
    },
    {
      key: 'g m',
      action: () => navigate('/monitoring'),
      description: 'Go to Monitoring',
      category: 'Navigation',
    },
    {
      key: 'g p',
      action: () => navigate('/providers'),
      description: 'Go to Providers',
      category: 'Navigation',
    },
    {
      key: 'g c',
      action: () => navigate('/config'),
      description: 'Go to Configuration',
      category: 'Navigation',
    },
    {
      key: 'g s',
      action: () => navigate('/security'),
      description: 'Go to Security Posture',
      category: 'Navigation',
    },
    {
      key: 'g b',
      action: () => navigate('/budgets'),
      description: 'Go to Budgets',
      category: 'Navigation',
    },
    {
      key: 'g j',
      action: () => navigate('/jobs'),
      description: 'Go to Jobs',
      category: 'Navigation',
    },
    {
      key: 'g i',
      action: () => navigate('/incidents'),
      description: 'Go to Incidents',
      category: 'Navigation',
    },
    {
      key: 'g d',
      action: () => navigate('/data-ops'),
      description: 'Go to Data Ops',
      category: 'Navigation',
    },
    {
      key: 'g k',
      action: () => navigate('/api-keys'),
      description: 'Go to API Keys',
      category: 'Navigation',
    },
    {
      key: 'g l',
      action: () => navigate('/logs'),
      description: 'Go to Logs',
      category: 'Navigation',
    },
    // Help & General
    {
      key: 'mod+k',
      displayKey: '⌘K / Ctrl+K',
      helpOnly: true,
      action: () => {},
      description: 'Quick jump to any page',
      category: 'General',
    },
    {
      key: '?',
      action: () => setIsHelpOpen(true),
      description: 'Show keyboard shortcuts',
      category: 'General',
    },
    {
      key: 'Escape',
      action: () => setIsHelpOpen(false),
      description: 'Close dialogs',
      category: 'General',
    },
  ]), [navigate]);

  // Track for "g" prefix shortcuts
  const [pendingPrefix, setPendingPrefix] = useState<string | null>(null);
  const prefixTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const clearPendingPrefixTimeout = useCallback(() => {
    if (prefixTimeoutRef.current) {
      clearTimeout(prefixTimeoutRef.current);
      prefixTimeoutRef.current = null;
    }
  }, []);

  const handleKeyDown = useCallback(
    (event: KeyboardEvent) => {
      // Don't trigger shortcuts when typing in inputs
      const target = event.target as HTMLElement;
      if (
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable
      ) {
        return;
      }

      const key = event.key.toLowerCase();

      // Handle escape for closing modals
      if (key === 'escape') {
        setIsHelpOpen(false);
        setPendingPrefix(null);
        clearPendingPrefixTimeout();
        return;
      }

      // Suppress global shortcuts while a modal dialog is open so routes cannot orphan active confirmations
      if (document.querySelector('[role="dialog"]') !== null) {
        setPendingPrefix(null);
        clearPendingPrefixTimeout();
        return;
      }

      // Handle ? for help (works across US and non-US layouts without requiring shiftKey)
      if (event.key === '?' && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        setPendingPrefix(null);
        clearPendingPrefixTimeout();
        setIsHelpOpen(true);
        return;
      }

      // Handle "g" prefix for navigation
      // Don't preventDefault on the initial chord key — screen readers use single-letter keys
      if (key === 'g' && !pendingPrefix && !event.ctrlKey && !event.metaKey) {
        setPendingPrefix('g');

        // Clear prefix after 2 seconds
        clearPendingPrefixTimeout();
        prefixTimeoutRef.current = setTimeout(() => {
          setPendingPrefix(null);
          prefixTimeoutRef.current = null;
        }, CHORD_TIMEOUT_MS);
        return;
      }

      // Handle second key after "g" prefix
      if (pendingPrefix === 'g') {
        const fullKey = `g ${key}`;
        const shortcut = shortcuts.find((s) => s.key === fullKey);

        if (shortcut) {
          event.preventDefault();
          shortcut.action();
        }

        setPendingPrefix(null);
        clearPendingPrefixTimeout();
        return;
      }

      // Handle single-key shortcuts
      const shortcut = shortcuts.find((s) => {
        if (s.helpOnly || s.key.includes(' ')) return false; // Skip help-only and multi-key shortcuts
        return (
          s.key.toLowerCase() === key &&
          !!s.ctrlKey === event.ctrlKey &&
          !!s.metaKey === event.metaKey &&
          !!s.shiftKey === event.shiftKey &&
          !!s.altKey === event.altKey
        );
      });

      if (shortcut) {
        event.preventDefault();
        shortcut.action();
      }
    },
    [clearPendingPrefixTimeout, pendingPrefix, shortcuts]
  );

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [handleKeyDown]);

  useEffect(() => () => {
    clearPendingPrefixTimeout();
  }, [clearPendingPrefixTimeout]);

  useEffect(() => {
    const handleHelpOpen = () => setIsHelpOpen(true);
    window.addEventListener(SHORTCUTS_HELP_EVENT, handleHelpOpen);
    return () => window.removeEventListener(SHORTCUTS_HELP_EVENT, handleHelpOpen);
  }, []);

  return {
    isHelpOpen,
    setIsHelpOpen,
    shortcuts,
    pendingPrefix,
  };
}

// Get shortcut groups for display
export function getShortcutGroups(shortcuts: ShortcutConfig[]) {
  const groups: Record<string, ShortcutConfig[]> = {};

  for (const shortcut of shortcuts) {
    if (!groups[shortcut.category]) {
      groups[shortcut.category] = [];
    }
    groups[shortcut.category].push(shortcut);
  }

  return groups;
}

// Format shortcut key for display
export function formatShortcutKey(shortcut: ShortcutConfig): string {
  if (shortcut.displayKey) {
    return shortcut.displayKey;
  }

  const parts: string[] = [];

  if (shortcut.ctrlKey) parts.push('Ctrl');
  if (shortcut.metaKey) parts.push('⌘');
  if (shortcut.altKey) parts.push('Alt');
  if (shortcut.shiftKey) parts.push('Shift');

  // Format the key
  let key = shortcut.key;
  if (key.includes(' ')) {
    // Multi-key shortcut like "g h"
    key = key.split(' ').map(k => k.toUpperCase()).join(' then ');
  } else {
    key = key.toUpperCase();
  }

  parts.push(key);

  return parts.join(' + ');
}
