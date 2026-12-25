import { DEFAULT_ANALYSIS_SUMMARY_PROMPT } from "@/utils/default-prompts"

export interface AnalysisPresetConfig {
  nameKey: string
  nameDefault: string
  systemPrompt: string
  userPrefix?: string
}

export const ANALYSIS_PRESETS: AnalysisPresetConfig[] = [
  {
    nameKey: 'mediaPage.presetComprehensiveAnalysis',
    nameDefault: 'Comprehensive Analysis',
    systemPrompt: DEFAULT_ANALYSIS_SUMMARY_PROMPT
  },
  {
    nameKey: 'mediaPage.presetBulletedNotes',
    nameDefault: 'Bulleted Notes',
    systemPrompt:
      'Summarize the content as concise, well-structured bulleted notes organized by topic. Preserve concrete facts, dates, names, and action items without filler.'
  },
  {
    nameKey: 'mediaPage.presetExecutiveSummary',
    nameDefault: 'Executive Summary',
    systemPrompt:
      'Provide an executive summary with key points, main conclusions, and recommendations. Keep it concise and actionable.'
  },
  {
    nameKey: 'mediaPage.presetCriticalReview',
    nameDefault: 'Critical Review',
    systemPrompt:
      'Act as a critical reviewer. Identify strengths, weaknesses, gaps in logic, and areas for improvement. Provide specific, actionable feedback.'
  },
  {
    nameKey: 'mediaPage.presetQAAnalysis',
    nameDefault: 'Q&A Analysis',
    systemPrompt:
      'Analyze the content and create a Q&A format response covering: What is it about? Who is it for? What are the key takeaways? What actions should be taken?'
  }
]
