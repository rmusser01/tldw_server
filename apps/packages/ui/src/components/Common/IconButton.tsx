import { toolbar } from "@/styles/tokens/toolbar"
import React from "react"

type IconButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  size?: "default" | "toolbar"
  ariaLabel: string
  hasPopup?: boolean | "menu" | "listbox" | "tree" | "grid" | "dialog"
  ariaExpanded?: boolean
  ariaControls?: string
  dataTestId?: string
  children: React.ReactNode
  className?: string
  title?: string
  disabled?: boolean
  type?: "button" | "submit" | "reset"
  onClick?: React.MouseEventHandler<HTMLButtonElement>
}

export const IconButton = React.forwardRef<HTMLButtonElement, IconButtonProps>(
  (
    {
      size = "default",
      ariaLabel,
      hasPopup,
      ariaExpanded,
      ariaControls,
      dataTestId,
      children,
      className,
      title,
      disabled,
      type = "button",
      onClick,
      ...buttonProps
    },
    ref
  ) => {
    const sizeClasses = size === "toolbar"
      ? toolbar.iconButton
      : "inline-flex items-center justify-center rounded-md min-w-[44px] min-h-[44px]"
    const baseClasses =
      "transition-colors duration-150 ease-out motion-reduce:transition-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
    return (
      <button
        {...buttonProps}
        ref={ref}
        type={type}
        className={[sizeClasses, baseClasses, className].filter(Boolean).join(" ")}
        aria-label={ariaLabel}
        aria-haspopup={hasPopup ?? buttonProps["aria-haspopup"]}
        aria-expanded={ariaExpanded ?? buttonProps["aria-expanded"]}
        aria-controls={ariaControls ?? buttonProps["aria-controls"]}
        data-testid={dataTestId}
        title={title ?? ariaLabel}
        disabled={disabled}
        onClick={onClick}>
        {children}
      </button>
    )
  }
)

IconButton.displayName = "IconButton"

export default IconButton
