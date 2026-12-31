import React, { useLayoutEffect, useRef } from "react"
import { Modal } from "antd"
import { useTranslation } from "react-i18next"
import type { StarterListApplyResponse } from "@/types/watchlists"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { buildWatchlistsModalChrome } from "../shared/watchlists-modal-layout"
import { StarterListsBrowser } from "./StarterListsBrowser"

export interface StarterListsModalProps {
  open: boolean
  onClose: () => void
  activeWatchlist?: { id: number; name: string } | null
  defaultTargetMode?: "create" | "current"
  onApplied?: (response: StarterListApplyResponse) => void
  onOpenDiscoveryChat?: () => void
}

export const StarterListsModal: React.FC<StarterListsModalProps> = ({
  open,
  onClose,
  activeWatchlist = null,
  defaultTargetMode,
  onApplied,
  onOpenDiscoveryChat
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const { isConstrained } = useWatchlistsViewport()
  const modalChrome = buildWatchlistsModalChrome(isConstrained, 760)
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)

  useLayoutEffect(() => {
    if (open) {
      if (!wasOpenRef.current) {
        restoreFocusTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }

    if (wasOpenRef.current) {
      wasOpenRef.current = false
      restoreFocusToElement(restoreFocusTargetRef.current)
    }
  }, [open])

  return (
    <Modal
      rootClassName="watchlists-portal"
      open={open}
      onCancel={onClose}
      footer={null}
      destroyOnHidden
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
      title={t("watchlists:starterLists.modalTitle", "Starter Packs")}
      data-testid="watchlists-starter-lists-modal"
    >
      <StarterListsBrowser
        activeWatchlist={activeWatchlist}
        defaultTargetMode={defaultTargetMode}
        onApplied={(response) => {
          onApplied?.(response)
          onClose()
        }}
        onOpenDiscoveryChat={
          onOpenDiscoveryChat
            ? () => {
                onClose()
                onOpenDiscoveryChat()
              }
            : undefined
        }
        onCancel={onClose}
      />
    </Modal>
  )
}
