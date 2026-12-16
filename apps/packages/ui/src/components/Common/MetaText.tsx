import React from "react"
import { cn } from "@/libs/utils"

type MetaTextProps = React.HTMLAttributes<HTMLSpanElement>

/** Ant Design's font reset overrides Tailwind sizes on Typography.Text (XP-15). */
export const MetaText = React.forwardRef<HTMLSpanElement, MetaTextProps>(
  ({ className, ...rest }, ref) => (
    <span
      {...rest}
      ref={ref}
      className={cn("text-caption text-text-muted", className)}
    />
  )
)

MetaText.displayName = "MetaText"
