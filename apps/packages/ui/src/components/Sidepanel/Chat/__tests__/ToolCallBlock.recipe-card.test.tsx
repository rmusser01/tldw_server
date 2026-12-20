// @vitest-environment jsdom

import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"

import { ToolCallBlock } from "../ToolCallBlock"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallback?: string | {
        defaultValue?: string
      }
    ) => {
      if (typeof fallback === "string") return fallback
      return fallback?.defaultValue || key
    }
  })
}))

const recipeToolCall = {
  id: "call_recipe",
  type: "function" as const,
  function: {
    name: "cooking.recipe_card.render",
    arguments: "{}"
  }
}

const recipePayload = {
  tldw_ui: {
    kind: "recipe_card",
    version: 1,
    recipe: {
      title: "Cajun Alfredo Sauce",
      servings: { value: 2, label: "2 servings" },
      ingredients: [
        {
          display: "3 tbsp butter",
          quantity: 3,
          unit: "tbsp",
          name: "butter",
          scalable: true
        }
      ],
      steps: [{ display: "Melt butter.", timer_seconds: null }],
      summary: null,
      notes: []
    }
  }
}

describe("ToolCallBlock recipe card rendering", () => {
  it("only puts overflowing tool output in the tab order and names each pane", async () => {
    const updates = new Set<() => void>()
    vi.stubGlobal("ResizeObserver", class {
      constructor(private update: () => void) {}
      observe() { updates.add(this.update) }
      disconnect() { updates.delete(this.update) }
    })
    try {
      const user = userEvent.setup()
      render(<ToolCallBlock toolCalls={[recipeToolCall]} results={[{ tool_call_id: recipeToolCall.id, content: "short" }]} />)
      const trigger = screen.getByRole("button", { name: /Recipe Card/ })
      await user.click(trigger)
      const args = screen.getByText("{}").parentElement!
      const result = screen.getByText("short").parentElement!
      expect(args.tabIndex).toBe(-1)
      expect(result.tabIndex).toBe(-1)
      Object.defineProperty(args, "scrollWidth", { value: 800, configurable: true })
      Object.defineProperty(result, "scrollHeight", { value: 500 })
      act(() => updates.forEach(update => update()))
      await user.tab()
      expect(screen.getByRole("region", { name: "Arguments" })).toHaveFocus()
      await user.tab()
      expect(screen.getByRole("region", { name: "Result" })).toHaveFocus()
      Object.defineProperty(args, "scrollWidth", { value: 0 })
      act(() => updates.forEach(update => update()))
      expect(args.tabIndex).toBe(-1)
      await user.click(trigger)
      expect(updates.size).toBe(0)
    } finally { vi.unstubAllGlobals() }
  })

  it("renders a valid recipe card tool result instead of raw JSON", async () => {
    render(
      <ToolCallBlock
        toolCalls={[recipeToolCall]}
        results={[
          {
            tool_call_id: "call_recipe",
            content: JSON.stringify(recipePayload)
          }
        ]}
      />
    )

    await userEvent.click(screen.getByRole("button", { name: /Recipe Card/i }))

    expect(screen.getByText("Recipe Card")).toBeInTheDocument()
    expect(screen.getByText("Cajun Alfredo Sauce")).toBeInTheDocument()
    expect(screen.getByText("3 tbsp butter")).toBeInTheDocument()
    expect(screen.queryByText(/"tldw_ui"/)).not.toBeInTheDocument()
  })

  it("uses shared typography for the generic details of a failed recipe tool result", async () => {
    render(
      <ToolCallBlock
        toolCalls={[recipeToolCall]}
        results={[
          {
            tool_call_id: "call_recipe",
            content: JSON.stringify({
              ok: false,
              error: "invalid recipe"
            }),
            error: true
          }
        ]}
      />
    )

    const disclosure = screen.getByRole("button", { name: /Recipe Card/i })
    expect(screen.getByText("Tool Calls (1)")).toHaveClass("text-caption")
    expect(disclosure).toHaveClass("text-caption")
    expect(disclosure).toHaveTextContent("Error")
    expect(disclosure).toHaveAttribute("aria-expanded", "false")

    const user = userEvent.setup()
    await user.tab()
    expect(disclosure).toHaveFocus()
    await user.keyboard("{Enter}")

    expect(disclosure).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByText("Arguments")).toHaveClass("text-label", "uppercase")
    expect(screen.getByText("Result")).toHaveClass("text-label", "uppercase")
    expect(screen.getByText("{}")).toHaveClass("text-caption")
    expect(screen.queryByText("Cajun Alfredo Sauce")).not.toBeInTheDocument()
    expect(screen.getByText("Error: invalid recipe")).toHaveClass("text-caption")
  })

  it("falls back to generic output for malformed recipe JSON", async () => {
    render(
      <ToolCallBlock
        toolCalls={[recipeToolCall]}
        results={[
          {
            tool_call_id: "call_recipe",
            content: "{"
          }
        ]}
      />
    )

    await userEvent.click(screen.getByRole("button", { name: /Recipe Card/i }))

    expect(screen.queryByText("Cajun Alfredo Sauce")).not.toBeInTheDocument()
    expect(screen.getByText("{")).toBeInTheDocument()
  })

  it("keeps valid recipe-shaped JSON generic for unknown tools", async () => {
    render(
      <ToolCallBlock
        toolCalls={[
          {
            ...recipeToolCall,
            function: {
              name: "other_tool",
              arguments: "{}"
            }
          }
        ]}
        results={[
          {
            tool_call_id: "call_recipe",
            content: JSON.stringify(recipePayload)
          }
        ]}
      />
    )

    await userEvent.click(screen.getByRole("button", { name: /other tool/i }))

    expect(screen.queryByRole("region", { name: "Cajun Alfredo Sauce" })).not.toBeInTheDocument()
    expect(screen.getByText(/"tldw_ui"/)).toBeInTheDocument()
  })
})
