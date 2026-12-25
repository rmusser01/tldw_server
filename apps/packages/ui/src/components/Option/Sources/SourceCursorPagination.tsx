import React from "react"
import { Button, Space } from "antd"
import { useTranslation } from "react-i18next"

export function useSourcePageHistory() {
  const [history, setHistory] = React.useState<string[]>([])
  const previous = React.useCallback(() => setHistory(current => current.slice(0, -1)), [])
  return {
    cursor: history[history.length - 1],
    previous,
    next: (cursor: string) => setHistory(current => [...current, cursor]),
    reset: () => setHistory([])
  }
}

export function SourceCursorPagination({
  history, nextCursor, empty
}: {
  history: ReturnType<typeof useSourcePageHistory>
  nextCursor?: string | null
  empty: boolean
}) {
  const { t } = useTranslation("common")
  const { cursor, previous } = history
  React.useEffect(() => {
    if (cursor && empty) previous()
  }, [cursor, empty, previous])
  if (!cursor && !nextCursor) return null
  return (
    <Space>
      <Button disabled={!history.cursor} onClick={history.previous}>
        {t("pagination.previous", "Previous page")}
      </Button>
      <Button disabled={!nextCursor} onClick={() => nextCursor && history.next(nextCursor)}>
        {t("pagination.next", "Next page")}
      </Button>
    </Space>
  )
}
