import React from "react"
import "@testing-library/jest-dom/vitest"
import { render, screen, fireEvent } from "@testing-library/react"
import { expect, it } from "vitest"
import { SoloDashboard } from "../SoloDashboard"
const state = {
  actors: {
    hero: {
      name: "Ira",
      sheet: { resources: { hp: { current: 3, maximum: 7 } } }
    },
    b: { name: "Bee", hp: 5 }
  },
  quests: {
    a: { title: "Find the bell", status: "active" },
    b: { title: "Lost", status: "completed" }
  },
  inventory: { key: { name: "Salt key", quantity: 2 } },
  notes: [{ text: "The tide turns" }],
  scene: { summary: "At the pier" }
}
it("rebuilds the current dashboard after reload and tolerates older sheets", () => {
  const { unmount } = render(<SoloDashboard state={state} readOnly={false} />)
  const panel = screen.getByRole("region", { name: "Adventure dashboard" })
  for (const text of [
    "Ira",
    "hp 3/7",
    "Salt key",
    "Find the bell",
    "The tide turns",
    "At the pier"
  ])
    expect(panel).toHaveTextContent(text)
  expect(panel).not.toHaveTextContent("Lost")
  fireEvent.change(screen.getByLabelText("Active hero"), {
    target: { value: "b" }
  })
  expect(panel).toHaveTextContent("HP 5")
  unmount()
  render(<SoloDashboard state={state} readOnly />)
  expect(screen.getByRole("region")).toHaveTextContent("hp 3/7")
  expect(screen.queryByRole("link", { name: "Dice" })).toBeNull()
})
