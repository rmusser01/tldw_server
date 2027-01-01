import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import { AvatarPat } from "../AvatarPat"

it("rewards rubbing an idle avatar, clears on interruption and leaves clicks alone", () => {
  const { rerender } = render(
    <AvatarPat enabled>
      <span>art</span>
    </AvatarPat>
  )
  const art = screen.getByText("art")
  fireEvent.mouseMove(art, { clientX: 5 })
  expect(screen.queryByTestId("pat-hearts")).toBeNull()
  for (const clientX of [22, 3, 24, 4]) fireEvent.mouseMove(art, { clientX })
  expect(screen.getByTestId("pat-hearts")).toHaveAttribute("aria-hidden", "true")
  rerender(
    <AvatarPat enabled={false}>
      <span>art</span>
    </AvatarPat>
  )
  expect(screen.queryByTestId("pat-hearts")).toBeNull()
  for (const clientX of [22, 3, 24, 4]) fireEvent.mouseMove(art, { clientX })
  expect(screen.queryByTestId("pat-hearts")).toBeNull()
})
