import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"

import { PromptAssistMenu } from "../PromptAssistMenu"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValue?: string,
      options?: Record<string, string>
    ) =>
      (defaultValue ?? _key).replace(
        /{{(\w+)}}/g,
        (_, key) => options?.[key] ?? ""
      )
  })
}))

describe("PromptAssistMenu", () => {
  it("renders the composer presentation as an icon-only 44px action in a body-level upward overlay", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        compact
        placement="top"
      />
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    expect(trigger).toHaveAttribute("title", "Improve prompt")
    expect(trigger).toHaveClass("h-11", "w-11")
    expect(trigger).not.toHaveTextContent("Improve my prompt")

    await user.click(trigger)
    const actions = screen.getByRole("group", {
      name: "Prompt improvement actions"
    })
    expect(actions).toHaveClass("fixed")
    expect(actions.parentElement).toBe(document.body)
    expect(trigger.parentElement).not.toContainElement(actions)
  })

  // Improve instructions opens this overlay from the Instructions sheet: at z-50 it sat under
  // antd's modal layer (z-index 1000) and could not be clicked.
  it("lifts its body-level upward overlay above an open sheet", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        placement="top"
      />
    )
    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    const actions = screen.getByRole("group", { name: "Prompt improvement actions" })
    expect(actions.parentElement).toBe(document.body)
    expect(actions).toHaveClass("z-[1100]")
    expect(actions).not.toHaveClass("z-50")
  })

  it("shows its name beside the icon when placed among labelled Tools controls", () => {
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        compact
        showLabel
        placement="top"
      />
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    expect(trigger).toHaveTextContent("Improve prompt")
    expect(trigger).not.toHaveClass("w-11")
  })

  // CC-07 (#3101): the 44px bordered trigger outweighed Send on desktop.
  it("keeps the compact trigger a 32px ghost icon beside Send on wider screens", () => {
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        compact
        placement="top"
      />
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    // Touch screens keep the 44px target; wider screens get the 32px toolbar size.
    expect(trigger).toHaveClass("h-11", "w-11", "sm:h-8", "sm:w-8")
    expect(trigger).toHaveClass("border-transparent", "bg-transparent")
    expect(trigger).not.toHaveClass("bg-surface")
  })

  it("keeps focus transitions into the upward overlay and restores the trigger on Escape", async () => {
    const user = userEvent.setup()
    render(
      <>
        <PromptAssistMenu
          draft="Draft"
          capability="supported"
          modelSelection={{ selected_model: "auto" }}
          onImproveNow={vi.fn()}
          onReviewChanges={vi.fn()}
          compact
          placement="top"
        />
        <button>After prompt actions</button>
      </>
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    trigger.focus()
    await user.keyboard("{Enter}")
    await user.tab()
    expect(screen.getByRole("button", { name: /Improve now/ })).toHaveFocus()
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(
      screen.queryByRole("group", { name: "Prompt improvement actions" })
    ).not.toBeInTheDocument()

    await user.click(trigger)
    await user.tab()
    await user.tab()
    await user.tab()
    expect(
      screen.getByRole("button", { name: "After prompt actions" })
    ).toHaveFocus()
    expect(
      screen.queryByRole("group", { name: "Prompt improvement actions" })
    ).not.toBeInTheDocument()

    await user.click(trigger)
    await user.click(
      screen.getByRole("button", { name: "After prompt actions" })
    )
    expect(
      screen.queryByRole("group", { name: "Prompt improvement actions" })
    ).not.toBeInTheDocument()
  })

  it("keeps the default downward disclosure inline for non-composer surfaces", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
      />
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    await user.click(trigger)
    const actions = screen.getByRole("group", {
      name: "Prompt improvement actions"
    })
    expect(actions).toHaveClass("absolute", "top-full", "mt-2")
    expect(trigger.parentElement).toContainElement(actions)
  })

  it("adds recipe building as the third PromptAssist action", async () => {
    const user = userEvent.setup()
    const onBuildFromRecipe = vi.fn()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        onBuildFromRecipe={onBuildFromRecipe}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))

    const actions = screen.getAllByRole("button").slice(1)
    expect(actions.map((action) => action.textContent)).toEqual([
      expect.stringContaining("Improve now"),
      expect.stringContaining("Review changes"),
      expect.stringContaining("Build from recipe")
    ])
    await user.click(screen.getByRole("button", { name: /Build from recipe/ }))
    expect(onBuildFromRecipe).toHaveBeenCalledTimes(1)
  })

  it("keeps local recipe building available without a model or draft", async () => {
    const user = userEvent.setup()
    const onBuildFromRecipe = vi.fn()
    render(
      <PromptAssistMenu
        draft=""
        capability="unknown"
        modelSelection={null}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        onBuildFromRecipe={onBuildFromRecipe}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    const recipeAction = screen.getByRole("button", {
      name: /Build from recipe/
    })
    expect(recipeAction).toBeEnabled()
    await user.click(recipeAction)
    expect(onBuildFromRecipe).toHaveBeenCalledTimes(1)
  })

  it("exposes exactly the two Track A actions and discloses an Auto route", async () => {
    const user = userEvent.setup()
    const onImproveNow = vi.fn()
    const onReviewChanges = vi.fn()
    render(
      <PromptAssistMenu
        draft="Summarize this report."
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={onImproveNow}
        onReviewChanges={onReviewChanges}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))

    expect(screen.getByText("Active model: Auto")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Improve now/ })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Review changes/ })
    ).toBeInTheDocument()
    expect(screen.queryByRole("menu")).not.toBeInTheDocument()
    expect(screen.queryByText(/Build from recipe/i)).not.toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: /Review changes/ }))
    expect(onReviewChanges).toHaveBeenCalledTimes(1)
    expect(onImproveNow).not.toHaveBeenCalled()
  })

  it("discloses the concrete route and invokes Improve now", async () => {
    const user = userEvent.setup()
    const onImproveNow = vi.fn()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{
          selected_model: "openai/gpt-5-mini",
          provider_hint: "openai"
        }}
        modelDisplayName="GPT-5 mini"
        onImproveNow={onImproveNow}
        onReviewChanges={vi.fn()}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    expect(
      screen.getByText("Active model: GPT-5 mini (OpenAI)")
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: /Improve now/ }))
    expect(onImproveNow).toHaveBeenCalledTimes(1)
  })

  it("CC-06: names the active model like the composer chip, without raw ids", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{
          selected_model: "tldw:mock-gpt-4o",
          provider_hint: "custom_openai_api"
        }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    expect(
      screen.getByText("Active model: mock-gpt-4o (Custom OpenAI API)")
    ).toBeInTheDocument()
  })

  it("offers model recovery and keeps model actions disabled without a route", async () => {
    const user = userEvent.setup()
    const onSelectModel = vi.fn()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={null}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
        onSelectModel={onSelectModel}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    expect(
      screen.getByText("Select a chat model to improve this draft.")
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /Improve now/ })).toBeDisabled()
    await user.click(screen.getByRole("button", { name: "Select model" }))
    expect(onSelectModel).toHaveBeenCalledTimes(1)
  })

  it.each([
    [
      "unsupported" as const,
      "Prompt improvement requires a newer server version."
    ],
    ["unknown" as const, "Reconnect to check prompt improvement availability."]
  ])(
    "fails closed with %s capability recovery",
    async (capability, recovery) => {
      const user = userEvent.setup()
      render(
        <PromptAssistMenu
          draft="Draft"
          capability={capability}
          modelSelection={{ selected_model: "auto" }}
          onImproveNow={vi.fn()}
          onReviewChanges={vi.fn()}
        />
      )

      await user.click(screen.getByRole("button", { name: "Improve prompt" }))
      expect(screen.getByText(recovery)).toBeInTheDocument()
      expect(
        screen.getByRole("button", { name: /Review changes/ })
      ).toBeDisabled()
    }
  )

  it("explains the empty-draft recovery and returns focus on Escape", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="   "
        capability="supported"
        modelSelection={{ selected_model: "auto" }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
      />
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    trigger.focus()
    await user.click(trigger)
    expect(
      screen.getByText("Write a draft to enable prompt improvement.")
    ).toBeInTheDocument()
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
  })

  it("treats a whitespace-only selected model as missing", async () => {
    const user = userEvent.setup()
    render(
      <PromptAssistMenu
        draft="Draft"
        capability="supported"
        modelSelection={{ selected_model: "   " }}
        onImproveNow={vi.fn()}
        onReviewChanges={vi.fn()}
      />
    )

    await user.click(screen.getByRole("button", { name: "Improve prompt" }))
    expect(
      screen.getByText("Select a chat model to improve this draft.")
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /Improve now/ })).toBeDisabled()
  })

  it("uses a native disclosure flow, closes on focus leave, and clamps to the viewport", async () => {
    const user = userEvent.setup()
    render(
      <>
        <PromptAssistMenu
          draft="Draft"
          capability="supported"
          modelSelection={{ selected_model: "auto" }}
          onImproveNow={vi.fn()}
          onReviewChanges={vi.fn()}
        />
        <button>After prompt actions</button>
      </>
    )

    const trigger = screen.getByRole("button", { name: "Improve prompt" })
    trigger.focus()
    await user.keyboard("{Enter}")
    const disclosure = screen.getByRole("group", {
      name: "Prompt improvement actions"
    })
    expect(disclosure).toHaveClass("max-w-[calc(100vw-1rem)]")
    expect(screen.queryByRole("menu")).not.toBeInTheDocument()

    await user.tab()
    expect(screen.getByRole("button", { name: /Improve now/ })).toHaveFocus()
    await user.tab()
    await user.tab()
    expect(
      screen.getByRole("button", { name: "After prompt actions" })
    ).toHaveFocus()
    expect(
      screen.queryByRole("group", { name: "Prompt improvement actions" })
    ).not.toBeInTheDocument()
  })
})
