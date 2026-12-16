import { Check } from "lucide-react"
import type { ReactNode } from "react"

/** Build a single checkable menu row with no nested interactive control. */
export function menuCheckboxItem(
  key: string,
  label: ReactNode,
  checked: boolean,
  onChange: (checked: boolean) => void
) {
  return {
    key,
    label,
    role: "menuitemcheckbox" as const,
    "aria-checked": checked,
    icon: (
      <span
        aria-hidden="true"
        className="inline-flex size-4 items-center justify-center rounded border border-border-strong text-primary"
      >
        {checked && <Check className="size-3" />}
      </span>
    ),
    onClick: () => onChange(!checked)
  }
}
