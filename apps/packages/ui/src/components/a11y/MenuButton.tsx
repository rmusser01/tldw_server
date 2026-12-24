import { isComposerComposing } from "@/hooks/useComposerCombobox"
import React from "react"
import { ConfigProvider, Dropdown, type DropdownProps } from "antd"
import { ChevronRight } from "lucide-react"
import { useMenuTriggerKeys } from "./useMenuTriggerKeys"
import { dismissMenuOnKeyDown } from "@/utils/menu-keyboard"

const enabledItem = ':is([role="menuitem"], [role="menuitemcheckbox"], [role="menuitemradio"]):not(:disabled):not([aria-disabled="true"])'

const submenuTrigger = '[aria-haspopup="true"], [aria-haspopup="menu"]'

// Ant handles Enter. Route Space on action rows through the same selection path.
function activateOnSpace(event: React.KeyboardEvent) {
  if (
    event.key !== " " || event.defaultPrevented ||
    event.altKey || event.ctrlKey || event.metaKey || event.shiftKey
  ) return
  const item = event.target
  if (!(item instanceof HTMLElement) || item !== item.ownerDocument.activeElement ||
    !item.matches(enabledItem)) return
  if (item.hasAttribute("aria-haspopup") && !item.matches(submenuTrigger)) return
  event.preventDefault()
  event.stopPropagation()
  if (event.repeat) return
  if (item.matches(submenuTrigger)) {
    // A click only toggles click-triggered submenus. Ant's Enter handler
    // opens either kind and moves focus into the portaled submenu.
    item.dispatchEvent(new KeyboardEvent("keydown", {
      key: "Enter", code: "Enter", keyCode: 13, bubbles: true, cancelable: true
    }))
  } else {
    item.click()
  }
}

type MenuTriggerProps = {
  onKeyDown: React.KeyboardEventHandler<HTMLElement>
  ref: React.RefCallback<HTMLElement>
  "aria-haspopup": "menu"
  "aria-expanded": boolean
  "aria-controls"?: string
}

type MenuButtonProps = Pick<DropdownProps, "classNames" | "disabled" | "getPopupContainer" | "open" | "placement"> & {
  menu: NonNullable<DropdownProps["menu"]>
  onOpenChange?: (open: boolean) => void
  children: (props: MenuTriggerProps) => React.ReactElement
}

/** Render a native button as the trigger for an Ant Design action menu. */
export function MenuButton({
  children,
  classNames,
  disabled,
  getPopupContainer,
  menu,
  onOpenChange,
  open,
  placement
}: MenuButtonProps) {
  const { getPopupContainer: clientContainer } = React.useContext(ConfigProvider.ConfigContext)
  // A modal focus trap rejects menu items portaled outside its dialog. Ant turns
  // off pointer events on a modal's dialog, but not on the container inside it.
  const menuContainer = React.useCallback(
    (trigger: HTMLElement) =>
      trigger.closest<HTMLElement>('.ant-modal-container, [role="dialog"], dialog') ??
      clientContainer?.(trigger) ?? trigger.ownerDocument.body,
    [clientContainer]
  )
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

  const onKeyDown = useMenuTriggerKeys(isOpen, menuId, enabledItem)

  const changeOpen = (next: boolean) => {
    if (open === undefined) setLocalOpen(next)
    onOpenChange?.(next)
  }
  const focusTrigger = () => triggerRef.current?.focus({ preventScroll: true })

  return (
    <Dropdown
      classNames={classNames}
      destroyOnHidden
      disabled={disabled}
      getPopupContainer={getPopupContainer ?? menuContainer}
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
        onKeyDownCapture: (event) => {
          // Ant handles Enter on the item before the menu's bubbling handler.
          if (isComposerComposing(event)) {
            event.stopPropagation()
            return
          }
          menu.onKeyDownCapture?.(event)
        },
        onKeyDown: (event) => {
          menu.onKeyDown?.(event)
          // Ant already handled submenu entry. Keep Enter out of page shortcuts.
          if (event.key === "Enter" && event.target instanceof HTMLElement &&
              event.target.matches(enabledItem) && event.target.matches(submenuTrigger)) {
            event.preventDefault()
            event.stopPropagation()
            return
          }
          activateOnSpace(event)
          // Ant moves focus up one level. Keep the dropdown's window listener
          // from closing the root as the same Escape bubbles out of the portal.
          if (event.key === "Escape" && event.target instanceof Element &&
              event.target.closest('[role="menu"]') !== event.currentTarget) {
            event.preventDefault()
            event.stopPropagation()
            return
          }
          dismissMenuOnKeyDown(event, () => {
            focusTrigger()
            changeOpen(false)
          })
        }
      }}>
      {children({
        ref: setTriggerRef,
        onKeyDown,
        "aria-haspopup": "menu",
        "aria-expanded": isOpen,
        "aria-controls": isOpen ? menuId : undefined
      })}
    </Dropdown>
  )
}
