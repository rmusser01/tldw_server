import React from "react"
import { Dropdown, type DropdownProps } from "antd"
import { ChevronRight } from "lucide-react"
import { getFirstVisibleFocusableElement } from "@/utils/focus-return"

type MenuTriggerProps = {
  ref: React.RefCallback<HTMLElement>
  "aria-haspopup": "menu"
  "aria-expanded": boolean
  "aria-controls"?: string
}

type MenuButtonProps = Pick<DropdownProps, "disabled" | "open" | "placement"> & {
  menu: NonNullable<DropdownProps["menu"]>
  onOpenChange?: (open: boolean) => void
  children: (props: MenuTriggerProps) => React.ReactElement
}

/** Render a native button as the trigger for an Ant Design action menu. */
export function MenuButton({
  children,
  disabled,
  menu,
  onOpenChange,
  open,
  placement
}: MenuButtonProps) {
  const generatedId = React.useId()
  const menuId = menu.id ?? generatedId
  const [localOpen, setLocalOpen] = React.useState(false)
  const isOpen = !disabled && (open ?? localOpen)
  const triggerRef = React.useRef<HTMLElement | null>(null)
  const setTriggerRef = React.useCallback((trigger: HTMLElement | null) => {
    triggerRef.current = trigger
  }, [])

  React.useEffect(() => {
    if (disabled) setLocalOpen(false)
  }, [disabled])

  React.useEffect(() => {
    if (!isOpen) return
    // Cancel focus if the portal closes before its first frame.
    const frame = requestAnimationFrame(() => {
      const popup = document.getElementById(menuId)
      if (!popup) return
      const focusTarget = getFirstVisibleFocusableElement(
        ':is([role="menuitem"], [role="menuitemcheckbox"]):not([aria-disabled="true"])',
        popup
      ) ?? popup
      // Focusing during placement must not scroll the page to the portal.
      focusTarget.focus({ preventScroll: true })
    })
    return () => cancelAnimationFrame(frame)
  }, [isOpen, menuId])

  const changeOpen = (next: boolean) => {
    if (open === undefined) setLocalOpen(next)
    onOpenChange?.(next)
  }
  const focusTrigger = () => triggerRef.current?.focus({ preventScroll: true })

  return (
    <Dropdown
      destroyOnHidden
      disabled={disabled}
      open={isOpen}
      placement={placement}
      trigger={["click"]}
      onOpenChange={changeOpen}
      menu={{
        expandIcon: (
          <ChevronRight aria-hidden="true" className="size-3 text-text-subtle rtl:rotate-180" />
        ),
        ...menu,
        id: menuId,
        tabIndex: -1,
        onClick: (event) => {
          menu.onClick?.(event)
          if (menu.selectable && menu.multiple) return
          // A submenu can be portaled separately from the root menu.
          const selectedMenu = event.domEvent.currentTarget.closest('[role="menu"]')
          const active = document.activeElement
          const focusInMenu = selectedMenu?.contains(active) ||
            document.getElementById(menuId)?.contains(active)
          if (event.domEvent.type === "keydown" && (focusInMenu || active === triggerRef.current)) {
            // Enter must not also activate the button that receives focus.
            event.domEvent.preventDefault()
          }
          if (focusInMenu) focusTrigger()
        },
        onKeyDown: (event) => {
          menu.onKeyDown?.(event)
          if (event.defaultPrevented || (event.key !== "Escape" && event.key !== "Tab")) return
          event.stopPropagation()
          // Tab continues from the trigger in document order, outside the portal.
          if (event.key === "Escape") event.preventDefault()
          focusTrigger()
          changeOpen(false)
        }
      }}>
      {children({
        ref: setTriggerRef,
        "aria-haspopup": "menu",
        "aria-expanded": isOpen,
        "aria-controls": isOpen ? menuId : undefined
      })}
    </Dropdown>
  )
}
