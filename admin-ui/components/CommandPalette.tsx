'use client';

import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { useRouter } from 'next/navigation';
import { Search } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { matchesNavigationQuery, type NavigationItem } from '@/lib/navigation';
import { requestSensitiveNavigation } from '@/lib/use-sensitive-navigation-guard';
import { cn } from '@/lib/utils';

export type CommandPaletteItem = NavigationItem & {
  section: string;
  shortcut?: string;
};

export interface CommandPaletteProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  items: CommandPaletteItem[];
}

export function CommandPalette({ open, onOpenChange, items }: CommandPaletteProps) {
  const router = useRouter();
  const listboxId = useId();
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const optionRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const lastSelectionSourceRef = useRef<'keyboard' | 'pointer'>('keyboard');

  const handleOpenChange = useCallback(
    (nextOpen: boolean) => {
      if (nextOpen) {
        lastSelectionSourceRef.current = 'keyboard';
      } else {
        setQuery('');
        setActiveIndex(0);
      }
      onOpenChange(nextOpen);
    },
    [onOpenChange]
  );

  useEffect(() => {
    const handleGlobalKeyDown = (event: globalThis.KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === 'k') {
        if (!open && document.querySelector('[role="dialog"]') !== null) {
          return;
        }
        event.preventDefault();
        handleOpenChange(!open);
      }
    };

    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, [handleOpenChange, open]);

  const filteredItems = useMemo(
    () => items.filter((item) => matchesNavigationQuery(item, item.section, query)),
    [items, query]
  );

  const clampedActiveIndex = filteredItems.length === 0
    ? -1
    : Math.min(activeIndex, filteredItems.length - 1);

  const activeOptionId = clampedActiveIndex >= 0
    ? `${listboxId}-option-${clampedActiveIndex}`
    : undefined;

  useEffect(() => {
    if (!open || !activeOptionId || lastSelectionSourceRef.current !== 'keyboard') {
      return;
    }
    const optionEl = optionRefs.current.get(activeOptionId);
    optionEl?.scrollIntoView?.({ block: 'nearest' });
  }, [open, activeOptionId]);

  const selectItem = useCallback(
    (item: CommandPaletteItem) => {
      handleOpenChange(false);
      if (requestSensitiveNavigation(item.href)) {
        router.push(item.href);
      }
    },
    [handleOpenChange, router]
  );

  const handleInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (filteredItems.length > 0) {
        lastSelectionSourceRef.current = 'keyboard';
        const current = clampedActiveIndex >= 0 ? clampedActiveIndex : 0;
        setActiveIndex((current + 1) % filteredItems.length);
      }
      return;
    }

    if (event.key === 'ArrowUp') {
      event.preventDefault();
      if (filteredItems.length > 0) {
        lastSelectionSourceRef.current = 'keyboard';
        const current = clampedActiveIndex >= 0 ? clampedActiveIndex : 0;
        setActiveIndex((current - 1 + filteredItems.length) % filteredItems.length);
      }
      return;
    }

    if (event.key === 'Enter') {
      event.preventDefault();
      const selected = clampedActiveIndex >= 0 ? filteredItems[clampedActiveIndex] : undefined;
      if (selected) {
        selectItem(selected);
      }
      return;
    }

    if (event.key === 'Escape') {
      event.preventDefault();
      handleOpenChange(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="p-0 gap-0 overflow-hidden sm:max-w-lg">
        <DialogHeader className="sr-only">
          <DialogTitle>Quick jump</DialogTitle>
          <DialogDescription>Search and jump to an admin page</DialogDescription>
        </DialogHeader>

        <div className="flex items-center border-b px-3 py-2.5 pr-10 focus-within:ring-2 focus-within:ring-ring focus-within:ring-inset">
          <Search className="mr-2 h-4 w-4 flex-shrink-0 text-muted-foreground" aria-hidden="true" />
          <Input
            role="combobox"
            aria-expanded={open}
            aria-controls={filteredItems.length > 0 ? listboxId : undefined}
            aria-autocomplete="list"
            aria-activedescendant={activeOptionId}
            aria-label="Search pages"
            value={query}
            onChange={(event) => {
              lastSelectionSourceRef.current = 'keyboard';
              setQuery(event.target.value);
              setActiveIndex(0);
            }}
            onKeyDown={handleInputKeyDown}
            placeholder="Jump to page..."
            autoFocus
            className="h-8 border-0 bg-transparent px-0 shadow-none focus-visible:ring-0"
          />
        </div>

        {filteredItems.length === 0 ? (
          <div className="max-h-80 overflow-y-auto p-2">
            <p role="status" className="py-6 text-center text-sm text-muted-foreground">
              No matching pages found.
            </p>
          </div>
        ) : (
          <div
            id={listboxId}
            role="listbox"
            aria-label="Navigation results"
            className="max-h-80 overflow-y-auto p-2"
          >
            <div className="space-y-0.5">
              {filteredItems.map((item, index) => {
                const Icon = item.icon;
                const isSelected = index === clampedActiveIndex;
                const optionId = `${listboxId}-option-${index}`;
                const chordKeys = item.shortcut ? item.shortcut.split(/\s+/).filter(Boolean) : [];

                return (
                  <button
                    key={item.href}
                    ref={(el) => {
                      if (el) {
                        optionRefs.current.set(optionId, el);
                      } else {
                        optionRefs.current.delete(optionId);
                      }
                    }}
                    id={optionId}
                    type="button"
                    role="option"
                    tabIndex={-1}
                    aria-selected={isSelected}
                    onClick={() => selectItem(item)}
                    onMouseEnter={() => {
                      lastSelectionSourceRef.current = 'pointer';
                      setActiveIndex(index);
                    }}
                    className={cn(
                      'flex w-full items-center justify-between gap-3 rounded-md px-3 py-2 text-left text-sm transition-colors',
                      isSelected
                        ? 'bg-accent text-accent-foreground'
                        : 'text-foreground hover:bg-muted'
                    )}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <Icon className="h-4 w-4 flex-shrink-0 text-muted-foreground" aria-hidden="true" />
                      <span className="truncate font-medium">{item.name}</span>
                    </span>
                    <span className="flex flex-shrink-0 items-center gap-2">
                      <span className="text-xs text-muted-foreground">{item.section}</span>
                      {chordKeys.length > 0 && (
                        <span className="flex items-center gap-1" aria-label={`Shortcut ${item.shortcut}`}>
                          {chordKeys.map((keyPart, keyIndex) => (
                            <kbd
                              key={`${item.href}-chord-${keyIndex}`}
                              className="rounded border bg-muted px-1.5 py-0.5 font-mono text-[10px] font-semibold text-muted-foreground"
                            >
                              {keyPart}
                            </kbd>
                          ))}
                        </span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        <div className="flex items-center justify-between border-t bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
          <span>Use ↑↓ to navigate, Enter to jump</span>
          <span>Esc to close</span>
        </div>
      </DialogContent>
    </Dialog>
  );
}

export default CommandPalette;
