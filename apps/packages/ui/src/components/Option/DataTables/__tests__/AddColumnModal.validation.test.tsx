import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { DataTableColumn } from "@/types/data-tables"
import { buildContentPayload } from "@/services/tldw/data-tables"
import { AddColumnModal } from "../AddColumnModal"

it("retains a blank draft, rejects a normalized duplicate and submits a trimmed column once", async () => {
  const user = userEvent.setup()
  const onAdd = vi.fn<(column: DataTableColumn) => void>()
  render(<AddColumnModal open onClose={vi.fn()} onAdd={onAdd}
    existingColumns={[{ id: "topic", name: " Topic ", type: "text" }]} />)
  const modal = within(await screen.findByRole("dialog", { name: "Add Column" }))
  const name = modal.getByRole("textbox", { name: "Column Name" })
  const description = modal.getByRole("textbox", { name: /description/i })
  const add = modal.getByRole("button", { name: "Add" })
  await user.type(description, "Keep my draft")
  await user.type(name, "  \u00a0 ")
  await user.click(add)
  expect(await modal.findByText("Please enter a column name")).toBeInTheDocument()
  expect(name).toHaveAttribute("aria-invalid", "true")
  expect(onAdd).not.toHaveBeenCalled()
  expect(description).toHaveValue("Keep my draft")

  await user.clear(name)
  await user.type(name, "  tOPic  ")
  await user.click(add)
  expect(await modal.findByText("A column with this name already exists")).toBeInTheDocument()
  expect(onAdd).not.toHaveBeenCalled()
  await user.clear(name)
  await user.type(name, "  Reading time  ")
  await user.click(add)
  await waitFor(() => expect(onAdd).toHaveBeenCalledOnce())
  const [column] = onAdd.mock.calls[0]
  expect(buildContentPayload([column], []).columns[0]).toMatchObject({
    name: "Reading time", description: "Keep my draft", type: "text"
  })
})
