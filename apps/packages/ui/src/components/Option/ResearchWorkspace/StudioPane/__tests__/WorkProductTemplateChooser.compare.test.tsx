import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { WorkProductTemplateChooser } from "../WorkProductTemplateChooser"
import {
  comparisonsOffered,
  normalizeResearchWorkspaceCapabilities
} from "../../research-workspace-capabilities"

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

it.each([
  ["an older server that does not know it", undefined, false],
  ["a server with the switch off", ["unavailable", "block", "comparisons_disabled"], false],
  ["a server with the switch on", ["ready", "allow", null], true],
  ["a server with the switch on but no model", ["unavailable", "block", "provider_unavailable"], true]
] as const)("reads the switch from %s", (_name, given, offered) => {
  const payload = normalizeResearchWorkspaceCapabilities({
    capabilities: given && {
      evidence_comparison: { status: given[0], mode: given[1], dependencies: [], reason_code: given[2] }
    }
  })
  expect(comparisonsOffered(payload)).toBe(offered)
})
