import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { WorkProductTemplateChooser } from "../WorkProductTemplateChooser"

const chooser = (onCompareEvidence?: () => void) => (
  <WorkProductTemplateChooser
    selectedTemplateId="literature_matrix"
    selectedSourceCount={0}
    onSelectTemplate={vi.fn()}
    disabled
    onCompareEvidence={onCompareEvidence}
  />
)

it("offers Compare evidence apart from the templates, even before a model or source is ready", () => {
  const compare = vi.fn()
  const { rerender } = render(chooser())
  expect(screen.queryByRole("button", { name: "Compare evidence" })).toBeNull()
  rerender(chooser(compare))
  fireEvent.click(screen.getByRole("button", { name: "Compare evidence" }))
  expect(compare).toHaveBeenCalledTimes(1)
})
