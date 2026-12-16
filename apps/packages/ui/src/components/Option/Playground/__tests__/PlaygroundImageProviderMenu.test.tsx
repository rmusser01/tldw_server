// @vitest-environment jsdom
import { useState } from "react"
import { createEvent, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { useImageBackend } from "@/hooks/playground/useImageBackend"
import { PlaygroundImageProviderMenu } from "../PlaygroundImageProviderMenu"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, initialValue: string) => useState(initialValue)
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback = key, values?: { backend: string }) =>
      fallback.replace("{{backend}}", values?.backend ?? "")
  })
}))

const imageModels = [{ id: "example", name: "Example backend", provider: "openai" }]

function Fixture() {
  const backend = useImageBackend({ imageModels })
  return (
    <PlaygroundImageProviderMenu
      items={backend.imageBackendMenuItems}
      currentKey={backend.imageBackendActiveKey}
      providerLabel={backend.imageBackendLabel}
      triggerLabel={backend.imageBackendBadgeLabel}
    />
  )
}

it("keeps the saved provider identified while focus moves between choices", async () => {
  const user = userEvent.setup()
  render(<Fixture />)
  const trigger = screen.getByRole("button", { name: "Image: none" })
  trigger.focus()
  await user.keyboard("{Enter}")

  const menuName = "Default image provider"
  const menu = await screen.findByRole("menu", { name: menuName })
  expect(trigger).toHaveAttribute("aria-controls", menu.id)
  const none = within(menu).getByRole("menuitem", { name: "None", current: true })
  const provider = within(menu).getByRole("menuitem", { name: /Example backend/ })
  await waitFor(() => expect(none).toHaveFocus())

  provider.focus()
  expect(provider).toHaveFocus()
  expect(none).toHaveAttribute("aria-current", "true")
  const enter = createEvent.keyDown(provider, { key: "Enter" })
  // Ant reads the legacy key code when activating a menu item.
  Object.defineProperty(enter, "keyCode", { value: 13 })
  fireEvent(provider, enter)
  expect(trigger).toHaveAttribute("aria-expanded", "false")
  expect(trigger).toHaveFocus()
  expect(trigger).toHaveAccessibleName("Image: OpenAI · Example backend")

  await user.keyboard("{Enter}")
  const reopened = await screen.findByRole("menu", { name: menuName })
  expect(within(reopened).getByRole("menuitem", { name: /Example backend/, current: true }))
    .toBeInTheDocument()
  await waitFor(() => expect(within(reopened).getByRole("menuitem", { name: "None" })).toHaveFocus())
  await user.keyboard("{Escape}")
  expect(trigger).toHaveFocus()
  expect(trigger).toHaveAttribute("aria-expanded", "false")
})
