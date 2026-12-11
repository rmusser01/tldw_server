import { useCallback, useEffect, useRef } from 'react';

const controls = 'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), [tabindex="0"]';

/** Controlled Radix dialogs have no DialogTrigger to receive focus on close. */
export function useConfirmationFocus() {
  const source = useRef<HTMLElement | null>(null);
  const sourceRow = useRef<HTMLElement | null>(null);
  const region = useRef<HTMLElement | null>(null);
  const stopWatching = useRef<(() => void) | undefined>(undefined);
  useEffect(() => () => stopWatching.current?.(), []);

  const capture = useCallback(() => {
    stopWatching.current?.();
    const element = document.activeElement;
    source.current = element instanceof HTMLElement && element !== document.body ? element : null;
    sourceRow.current = source.current?.closest<HTMLElement>('tr, [role="row"], [role="listitem"]') ?? null;
    region.current = source.current?.closest<HTMLElement>('table, [role="grid"], [role="table"], [role="region"], section, form, main') ?? null;
  }, []);

  const restore = useCallback((event: Event) => {
    const trigger = source.current;
    if (!trigger) return;
    event.preventDefault();
    const scope = region.current;
    const focusSurvivor = () => {
      for (const container of [scope, document.querySelector('main')]) {
        if (!container?.isConnected) continue;
        for (const control of container.querySelectorAll<HTMLElement>(controls)) {
          if (control === trigger || sourceRow.current?.contains(control) || control.closest('[hidden], [inert]')) continue;
          control.focus();
          if (document.activeElement === control) return;
        }
      }
    };
    if (!trigger.isConnected || trigger.matches(':disabled')) {
      focusSurvivor();
      return;
    }
    trigger.focus();
    if (!scope) return;
    // A confirmed row may disappear after its network mutation completes.
    const observer = new MutationObserver(() => {
      if (trigger.isConnected && !trigger.matches(':disabled')) return;
      stop();
      if (document.activeElement === document.body || document.activeElement === trigger) focusSurvivor();
    });
    const leave = (focus: FocusEvent) => {
      if (focus.target !== trigger && focus.target !== document.body) stop();
    };
    const stop = () => {
      observer.disconnect();
      document.removeEventListener('focusin', leave);
      stopWatching.current = undefined;
    };
    stopWatching.current = stop;
    document.addEventListener('focusin', leave);
    observer.observe(scope.parentElement ?? scope, { childList: true, subtree: true, attributes: true, attributeFilter: ['disabled'] });
  }, []);
  return { capture, restore };
}
