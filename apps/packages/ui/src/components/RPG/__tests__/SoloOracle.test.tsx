import React from "react"
import "@testing-library/jest-dom/vitest"
import { render, screen, fireEvent, waitFor } from "@testing-library/react"
import { QueryClientProvider, QueryClient } from "@tanstack/react-query"
import { expect, it, vi } from "vitest"
import { SoloOracle } from "../SoloOracle"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
vi.mock("@/services/tldw/rpg", () => ({ rpg: { roll: vi.fn() } }))
const session = { id: 3, last_event_sequence: 8 } as RpgSession
const result = {
  oracle: {
    kind: "question",
    prompt: "Is the gate open?",
    chance: 50,
    chaos: 7
  },
  odds: 60,
  answer: "Yes · Twist",
  expression: "1d100",
  total: 22,
  values: [22]
}
function view(rolls: unknown = [], readOnly = false) {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <SoloOracle session={session} rolls={rolls} readOnly={readOnly} />
    </QueryClientProvider>
  )
}
it("shows odds and retries exactly the original question before restoring saved answers", async () => {
  vi.mocked(rpg.roll)
    .mockRejectedValueOnce(new Error("lost"))
    .mockResolvedValue({ result })
  const { unmount } = view()
  fireEvent.change(screen.getByLabelText("Oracle question"), {
    target: { value: result.oracle.prompt }
  })
  fireEvent.change(screen.getByLabelText("Chaos"), { target: { value: "7" } })
  expect(screen.getByText(/60% yes/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Ask oracle" }))
  fireEvent.click(await screen.findByRole("button", { name: "Retry save" }))
  await screen.findByText(/Yes · Twist/)
  const calls = vi.mocked(rpg.roll).mock.calls
  expect(calls[0]).toEqual([
    expect.any(String),
    session,
    { expression: "1d100", oracle: result.oracle }
  ])
  expect(calls[0]).toEqual(calls[1])
  unmount()
  view([{ result }], true)
  expect(screen.getByText(/Yes · Twist/)).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Ask oracle" })).toBeNull()
})
it("requires multiple table rows and uses a matching die", async () => {
  vi.mocked(rpg.roll).mockClear().mockResolvedValue({ result })
  view()
  fireEvent.change(screen.getByLabelText("Oracle mode"), {
    target: { value: "table" }
  })
  const entries = screen.getByLabelText("Table rows")
  fireEvent.change(entries, { target: { value: "Rain" } })
  expect(screen.getByRole("button", { name: "Roll on table" })).toBeDisabled()
  fireEvent.change(entries, { target: { value: "Rain\nSun\nFog" } })
  fireEvent.click(screen.getByRole("button", { name: "Roll on table" }))
  await waitFor(() =>
    expect(rpg.roll).toHaveBeenCalledWith(expect.any(String), session, {
      expression: "1d3",
      oracle: { kind: "table", entries: ["Rain", "Sun", "Fog"] }
    })
  )
})

it("does not resurrect a locally displayed roll once five newer answers arrive", async () => {
  vi.mocked(rpg.roll).mockClear().mockResolvedValue({ roll_id: "old", result })
  const client = new QueryClient()
  const board = (rolls: unknown[]) => (
    <QueryClientProvider client={client}>
      <SoloOracle session={session} rolls={rolls} readOnly={false} />
    </QueryClientProvider>
  )
  const { rerender } = render(board([]))
  fireEvent.change(screen.getByLabelText("Oracle mode"), {
    target: { value: "scene" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Check scene" }))
  await screen.findByText(/Yes · Twist/)
  expect(rpg.roll).toHaveBeenCalledWith(expect.any(String), session, {
    expression: "1d10",
    oracle: { kind: "scene", chaos: 5 }
  })
  rerender(
    board([
      { roll_id: "old", result },
      ...Array.from({ length: 5 }, (_, i) => ({
        roll_id: String(i),
        result: { ...result, answer: "New " + i }
      }))
    ])
  )
  expect(screen.queryByText(/Yes · Twist/)).toBeNull()
  expect(screen.getByText(/New 0/)).toBeVisible()
})
