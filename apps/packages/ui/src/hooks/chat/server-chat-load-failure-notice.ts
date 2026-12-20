type NotificationApi = {
  error: (payload: { message: string; description?: string; key?: string }) => void
}

/**
 * Tell the user a saved chat failed to load (CS-06).
 *
 * With nothing on screen, the transcript shows a "Couldn't load this
 * conversation" panel with Retry, so a toast would only repeat it. When
 * messages are already shown, a toast is the only signal; it uses plain words
 * and leaves the raw request error to the panel's technical details.
 */
export const notifyServerChatLoadFailure = ({
  notification,
  feedback,
  messagesShown
}: {
  notification: NotificationApi
  feedback: { message: string; description: string }
  messagesShown: number
}) => {
  if (messagesShown === 0) return false
  notification.error({
    key: "server-chat-load-failure",
    ...feedback
  })
  return true
}
