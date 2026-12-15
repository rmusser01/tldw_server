import { describe, expect, it } from "vitest"
import { findActiveTemplateUsage } from "../template-usage"

describe("template usage detector", () => {
  it("finds active monitor usage across nested and legacy output_prefs fields", () => {
    const usage = findActiveTemplateUsage(
      [
        {
          id: 1,
          name: "Daily Brief",
          active: true,
          output_prefs: {
            template: { default_name: "brief-template" }
          }
        },
        {
          id: 2,
          name: "Weekly Digest",
          active: true,
          output_prefs: {
            template_name: "BRIEF-template"
          }
        },
        {
          id: 3,
          name: "Inactive Monitor",
          active: false,
          output_prefs: {
            template_name: "brief-template"
          }
        }
      ] as any,
      "brief-template"
    )

    expect(usage).toEqual([
      { id: 1, name: "Daily Brief" },
      { id: 2, name: "Weekly Digest" }
    ])
  })

  it("returns empty when no active monitor references the template", () => {
    const usage = findActiveTemplateUsage(
      [
        {
          id: 10,
          name: "No Template",
          active: true,
          output_prefs: {}
        }
      ] as any,
      "missing-template"
    )
    expect(usage).toEqual([])
  })

  it("detects canonical v1 briefing_pipeline.text.template_name usage", () => {
    const usage = findActiveTemplateUsage(
      [
        {
          id: 21,
          name: "Pipeline Monitor",
          active: true,
          output_prefs: {
            briefing_pipeline: {
              text: {
                enabled: true,
                format: "md",
                template_name: "executive-digest"
              }
            }
          }
        },
        {
          id: 22,
          name: "Inactive Pipeline Monitor",
          active: false,
          output_prefs: {
            briefing_pipeline: {
              text: {
                enabled: true,
                template_name: "executive-digest"
              }
            }
          }
        }
      ] as any,
      "Executive-Digest"
    )

    expect(usage).toEqual([{ id: 21, name: "Pipeline Monitor" }])
  })
})
