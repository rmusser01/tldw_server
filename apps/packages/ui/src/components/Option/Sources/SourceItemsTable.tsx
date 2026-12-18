import React from "react"
import { Button, Card, Empty, Space, Typography } from "antd"
import { useTranslation } from "react-i18next"

import { Pagination } from "@/components/Media/Pagination"
import { getDesignSystemState } from "@/design-system"
import type { IngestionSourceItem } from "@/types/ingestion-sources"

export type SourceItemsFilter = "all" | "detached" | "degraded"
const PAGE_SIZE = 50

type SourceItemsTableProps = {
  items: IngestionSourceItem[]
  filter: SourceItemsFilter
  onFilterChange: (filter: SourceItemsFilter) => void
  onReattach: (itemId: string) => void
  serverPaged?: boolean
  isReattaching?: boolean
}

export const SourceItemsTable: React.FC<SourceItemsTableProps> = ({
  items,
  filter,
  onFilterChange,
  onReattach,
  serverPaged = false,
  isReattaching = false
}) => {
  const { t } = useTranslation(["sources"])
  const degradedState = getDesignSystemState("degraded")
  const [page, setPage] = React.useState(1)
  const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
  const currentPage = Math.min(page, pages)
  const start = (currentPage - 1) * PAGE_SIZE
  const visibleItems = items.slice(start, start + PAGE_SIZE)
  const list = React.useRef<HTMLDivElement>(null)
  const reattachButton = React.useRef<HTMLElement | null>(null)

  React.useEffect(() => {
    if (page > pages) setPage(pages)
    const previous = reattachButton.current
    if (previous && !previous.isConnected) {
      if (document.activeElement === document.body) list.current?.focus()
      reattachButton.current = null
    }
  }, [items, page, pages])

  const selectFilter = (next: SourceItemsFilter) => {
    if (next !== filter) setPage(1)
    onFilterChange(next)
  }

  return (
    <div className="space-y-4" role="region" aria-label={t("sources:items.title", "Tracked items")} tabIndex={-1} ref={list}>
      <Space wrap>
        <Button type={filter === "all" ? "primary" : "default"} aria-pressed={filter === "all"} onClick={() => selectFilter("all")}>
          All items
        </Button>
        <Button
          type={filter === "detached" ? "primary" : "default"}
          aria-pressed={filter === "detached"} onClick={() => selectFilter("detached")}>
          Detached
        </Button>
        <Button
          type={filter === "degraded" ? "primary" : "default"}
          aria-pressed={filter === "degraded"} onClick={() => selectFilter("degraded")}>
          {degradedState.label}
        </Button>
      </Space>

      {items.length === 0 ? (
        <Empty description="No tracked items match this filter." />
      ) : (
        <div className="space-y-3">
          {visibleItems.map((item) => (
            <Card key={item.id} size="small">
              <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                <div className="space-y-1">
                  <Typography.Text strong>{item.normalized_relative_path}</Typography.Text>
                  <div>
                    <Typography.Text type="secondary">{item.sync_status}</Typography.Text>
                  </div>
                </div>
                {item.sync_status === "conflict_detached" ? (
                  <Button loading={isReattaching} onClick={event => {
                    reattachButton.current = event.currentTarget
                    onReattach(item.id)
                  }}>
                    Reattach
                  </Button>
                ) : null}
              </div>
            </Card>
          ))}
          {!serverPaged && <Pagination currentPage={currentPage} totalPages={pages} onPageChange={setPage}
            totalItems={items.length} itemsPerPage={PAGE_SIZE} currentItemsCount={visibleItems.length} />}
        </div>
      )}
    </div>
  )
}
