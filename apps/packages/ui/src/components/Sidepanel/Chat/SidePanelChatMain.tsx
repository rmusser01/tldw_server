import React from "react"
import { ChatTranscriptNavigation } from "@/components/Common/ChatTranscriptNavigation"

export function SidePanelChatMain({ sidebarOverlayOpen, children }: {
  sidebarOverlayOpen: boolean
  children: React.ReactNode
}) {
  return (
    <main
      className="relative flex h-dvh min-w-0 flex-1 flex-col overflow-x-hidden bg-bg"
      data-testid="chat-main"
      aria-hidden={sidebarOverlayOpen || undefined}
      ref={element => {
        element?.toggleAttribute("inert", sidebarOverlayOpen)
      }}
    >
      <ChatTranscriptNavigation>{children}</ChatTranscriptNavigation>
    </main>
  )
}
