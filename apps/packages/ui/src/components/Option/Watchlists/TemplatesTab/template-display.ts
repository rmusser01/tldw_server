import type { TFunction } from "i18next"

/** Plain names for the templates that ship in Config_Files/templates/watchlists. */
const BUILT_IN: Record<string, { name: string; description: string }> = {
  briefing_markdown: { name: "Briefing", description: "Numbered list of updates with short summaries." },
  cti_osint_report_markdown: {
    name: "Threat intelligence report",
    description: "Executive summary, findings, alert matches and evidence."
  },
  daily_md: { name: "Simple list", description: "Numbered headlines only." },
  grouped_briefing_markdown: {
    name: "Grouped briefing",
    description: "Updates grouped together, with an executive summary when one is available."
  },
  mece_markdown: { name: "Briefing by tag", description: "Every update listed once, under its first tag." },
  news_briefing_markdown: { name: "News briefing", description: "What changed, then a timeline and the sources used." },
  newsletter_html: { name: "Newsletter (HTML)", description: "One section per update, ready to email." },
  newsletter_markdown: { name: "Newsletter (Markdown)", description: "One section per update, with a link to the full article." },
  reading_digest_suggestions: { name: "Reading digest", description: "Digest items, followed by suggested reads." }
}

/** People's own templates keep the name and description they were saved with. */
export const getTemplateDisplay = (
  template: { name: string; description?: string | null },
  t: TFunction
): { name: string; description: string } => {
  const builtIn = BUILT_IN[template.name]
  if (!builtIn) return { name: template.name, description: template.description || "" }
  return {
    name: t(`watchlists:templates.builtIn.${template.name}.name`, builtIn.name),
    description: template.description || t(`watchlists:templates.builtIn.${template.name}.description`, builtIn.description)
  }
}
