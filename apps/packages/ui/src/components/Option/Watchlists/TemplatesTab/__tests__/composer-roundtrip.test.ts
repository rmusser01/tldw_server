import { describe, expect, it } from "vitest"

import {
  compileComposerAstToTemplate,
  parseTemplateToComposerAst
} from "../composer-roundtrip"
import type { ComposerAst } from "../composer-types"

describe("composer-roundtrip", () => {
  it("uses deterministic node ids when parsing identical content repeatedly", () => {
    const content = [
      "# {{ title }}",
      "",
      "{% for item in items %}",
      "## {{ item.title }}",
      "{% endfor %}",
      "",
      "Footer copy"
    ].join("\n")

    const first = parseTemplateToComposerAst(content)
    const second = parseTemplateToComposerAst(content)

    expect(first.nodes.map((node) => node.id)).toEqual(second.nodes.map((node) => node.id))
  })

  it("losslessly preserves block types, ids, enabled state, and AI prompt configs across compile and parse", () => {
    const ast: ComposerAst = {
      schema_version: "1.0.0",
      nodes: [
        {
          id: "header-custom",
          type: "HeaderBlock",
          source: "# {{ title }}",
          enabled: true
        },
        {
          id: "intro-custom",
          type: "IntroSummaryBlock",
          source: "{% if has_briefing_summary %}\n{{ briefing_summary }}\n{% endif %}",
          enabled: true,
          config: {
            prompt: "Summarize in 2 crisp bullet points.",
            style: "executive",
            length_target: "short"
          }
        },
        {
          id: "group-disabled",
          type: "GroupSectionBlock",
          source: "{% for group in groups %}\n## {{ group.name }}\n{% endfor %}",
          enabled: false,
          config: {
            prompt: "Add transitions between groups.",
            length_target: "medium"
          }
        },
        {
          id: "cta-custom",
          type: "CtaFooterBlock",
          source: "Reply with topic suggestions.",
          enabled: true,
          config: {
            prompt: "Short friendly sign-off."
          }
        },
        {
          id: "flow-custom",
          type: "FinalFlowCheckBlock",
          source: "{# final flow-check placeholder #}",
          enabled: true
        }
      ]
    }

    const compiled = compileComposerAstToTemplate(ast)
    expect(compiled).toContain("{# tldw:block ")
    expect(compiled).toContain("{# tldw:endblock #}")
    // Disabled block is wrapped in {% if false %} so Jinja skips rendering it
    expect(compiled).toContain("{% if false %}")

    const reparsed = parseTemplateToComposerAst(compiled)
    expect(reparsed.nodes).toHaveLength(5)
    expect(reparsed.nodes[0]).toMatchObject({
      id: "header-custom",
      type: "HeaderBlock",
      source: "# {{ title }}",
      enabled: true
    })
    expect(reparsed.nodes[1]).toMatchObject({
      id: "intro-custom",
      type: "IntroSummaryBlock",
      enabled: true,
      config: {
        prompt: "Summarize in 2 crisp bullet points.",
        style: "executive",
        length_target: "short"
      }
    })
    expect(reparsed.nodes[2]).toMatchObject({
      id: "group-disabled",
      type: "GroupSectionBlock",
      source: "{% for group in groups %}\n## {{ group.name }}\n{% endfor %}",
      enabled: false,
      config: {
        prompt: "Add transitions between groups.",
        length_target: "medium"
      }
    })
    expect(reparsed.nodes[3]).toMatchObject({
      id: "cta-custom",
      type: "CtaFooterBlock",
      source: "Reply with topic suggestions.",
      enabled: true,
      config: {
        prompt: "Short friendly sign-off."
      }
    })
    expect(reparsed.nodes[4]).toMatchObject({
      id: "flow-custom",
      type: "FinalFlowCheckBlock",
      enabled: true
    })
  })
})
