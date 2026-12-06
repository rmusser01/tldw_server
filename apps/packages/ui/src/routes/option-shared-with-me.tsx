import OptionLayout from "~/components/Layouts/Layout"
import { useQueryClient } from "@tanstack/react-query"
import { useEffect, useState } from "react"
import { SharedWithMe } from "@/components/Option/SharedWithMe"
import { LinkedChatbooks } from "@/components/Option/LinkedChatbooks"
import { sharingKeys } from "@/hooks/useSharing"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

export function RecipientSharedLibrary() {
  const client = useQueryClient()
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const refresh = (changed: boolean) => {
      if (changed) {
        client.removeQueries({ queryKey: sharingKeys.sharedWithMe() })
        setRevision((value) => value + 1)
      }
    }
    // An account may have changed while the library was closed.
    refresh(true)
    return watchChatAccountChanges(refresh)
  }, [client])
  if (!revision) return null
  return (
    <div key={revision} className="w-full space-y-4">
      <SharedWithMe />
      <LinkedChatbooks />
    </div>
  )
}

const OptionSharedWithMe = () => {
  return (
    <OptionLayout>
      <RecipientSharedLibrary />
    </OptionLayout>
  )
}

export default OptionSharedWithMe
