import React from "react"
import { Tooltip, type TooltipProps } from "antd"
import { NotepadText } from "lucide-react"
import { useNotesDockStore } from "@/store/notes-dock"
import { classNames } from "@/libs/class-name"
import { useMobile } from "@/hooks/useMediaQuery"

type NotesDockButtonProps = {
  className?: string
  tooltipPlacement?: TooltipProps["placement"]
  ariaLabel?: string
  appearance?: "primary" | "ghost"
}

export const NotesDockButton: React.FC<NotesDockButtonProps> = ({
  className,
  tooltipPlacement = "right",
  ariaLabel = "Quick note",
  appearance = "ghost"
}) => {
  const shortcutHint = "Ctrl/Cmd+Shift+N"
  const desktopHint = "Desktop only"
  const isMobile = useMobile()
  const { isOpen, setOpen } = useNotesDockStore((state) => ({
    isOpen: state.isOpen,
    setOpen: state.setOpen
  }))

  if (isMobile) return null

  const handleClick = () => {
    if (isOpen) {
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("tldw:notes-dock-request-close"))
      }
      return
    }
    setOpen(true)
  }

  const buttonClassName =
    appearance === "ghost"
      ? classNames(
          "flex items-center justify-center",
          "size-8 shrink-0 rounded-lg [@media(pointer:coarse)]:min-w-11 [@media(pointer:coarse)]:min-h-11",
          isOpen ? "bg-surface text-text" : "text-text-muted",
          "hover:bg-surface hover:text-text",
          "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        )
      : classNames(
          "flex items-center justify-center",
          "size-10 shrink-0 rounded-lg [@media(pointer:coarse)]:min-w-11 [@media(pointer:coarse)]:min-h-11",
          "bg-primary hover:bg-primaryStrong",
          "text-primary-foreground hover:text-primary-strong-foreground shadow-sm",
          "transition-colors duration-150",
          "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2",
          "focus-visible:ring-offset-surface"
        )

  return (
    <Tooltip title={`${ariaLabel} (${desktopHint} · ${shortcutHint})`} placement={tooltipPlacement}>
      <button
        type="button"
        onClick={handleClick}
        aria-label={ariaLabel}
        aria-keyshortcuts="Control+Shift+N Meta+Shift+N"
        aria-pressed={isOpen}
        aria-haspopup="dialog"
        aria-expanded={isOpen}
        className={classNames(buttonClassName, className)}
      >
        {/* Not StickyNote: that is the Notes page's icon (XP-11). */}
        <NotepadText className={appearance === "ghost" ? "size-4" : "size-5"} />
      </button>
    </Tooltip>
  )
}

export default NotesDockButton
