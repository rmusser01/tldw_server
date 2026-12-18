import { useState, useEffect, useCallback } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import {
  generateQuiz as generateCanonicalQuiz,
  type QuestionType as CanonicalQuestionType
} from "@/services/quizzes"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"
import { useStoreChatModelSettings } from "@/store/model"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import { saveQuizToHistory, getQuizHistory, updateQuizAnswers, type QuizHistoryEntry } from "./offlineQueue"

/**
 * Question type options presented in Document Workspace
 */
export type QuestionType = "multiple_choice" | "true_false" | "short_answer" | "mixed"

/**
 * Difficulty level options
 */
export type DifficultyLevel = "easy" | "medium" | "hard"

/**
 * Quiz generation options
 */
export interface QuizGenerationOptions {
  numQuestions?: number
  questionType?: QuestionType
  difficulty?: DifficultyLevel
  llmProvider?: string
  model?: string
}

/**
 * A single quiz question normalized for Document Workspace
 */
export interface QuizQuestion {
  id?: number
  question: string
  options?: string[]
  correctAnswer: string
  explanation?: string
}

/**
 * Quiz response normalized for Document Workspace
 */
export interface QuizResponse {
  quizId: string
  serverQuizId?: number
  mediaId: number
  questions: QuizQuestion[]
  generatedAt: string
}

const DEFAULT_OPTIONS: Required<Pick<QuizGenerationOptions, "numQuestions" | "questionType" | "difficulty">> = {
  numQuestions: 5,
  questionType: "multiple_choice",
  difficulty: "medium"
}

function mapQuestionTypes(type: QuestionType): CanonicalQuestionType[] {
  switch (type) {
    case "multiple_choice":
      return ["multiple_choice"]
    case "true_false":
      return ["true_false"]
    case "short_answer":
      return ["fill_blank"]
    case "mixed":
      return ["multiple_choice", "true_false", "fill_blank"]
  }
}

function resolveCorrectAnswer(
  rawCorrect: unknown,
  options?: string[] | null,
  questionType?: string
): string {
  if (typeof rawCorrect === "number" && Array.isArray(options) && options[rawCorrect] !== undefined) {
    return String(options[rawCorrect])
  }
  if (Array.isArray(rawCorrect) && rawCorrect.length > 0) {
    if (typeof rawCorrect[0] === "number" && Array.isArray(options)) {
      return rawCorrect
        .map((idx) => (typeof idx === "number" && options[idx] !== undefined ? options[idx] : String(idx)))
        .join(", ")
    }
    return rawCorrect.map(String).join(", ")
  }
  if (typeof rawCorrect === "boolean") {
    return rawCorrect ? "True" : "False"
  }
  if (typeof rawCorrect === "string") {
    const trimmed = rawCorrect.trim()
    if (questionType === "true_false") {
      if (trimmed.toLowerCase() === "true") return "True"
      if (trimmed.toLowerCase() === "false") return "False"
    }
    if (/^\d+$/.test(trimmed) && Array.isArray(options)) {
      const idx = Number(trimmed)
      if (options[idx] !== undefined) return String(options[idx])
    }
    return trimmed
  }
  return rawCorrect != null ? String(rawCorrect) : ""
}

/**
 * Hook for generating quizzes from document content using the canonical authenticated Quizzes API (ADR-146).
 */
export function useDocumentQuiz(documentId: number | null) {
  const queryClient = useQueryClient()
  const { selectedModel } = useSelectedModel()
  const apiProvider = useStoreChatModelSettings((s) => s.apiProvider)

  const generateMutation = useMutation({
    mutationFn: async (options: QuizGenerationOptions = {}): Promise<QuizResponse> => {
      if (!documentId) {
        throw new Error("No document selected")
      }

      const merged = { ...DEFAULT_OPTIONS, ...options }
      const rawModel = options.model || selectedModel || undefined
      const parsedSelection = rawModel
        ? parseProviderQualifiedModelSelection(rawModel)
        : null
      const model = parsedSelection?.modelId || rawModel
      const provider =
        options.llmProvider || parsedSelection?.provider || apiProvider || undefined

      const data = await generateCanonicalQuiz({
        media_id: documentId,
        num_questions: merged.numQuestions,
        question_types: mapQuestionTypes(merged.questionType),
        difficulty: merged.difficulty,
        ...(provider ? { api_provider: provider } : {}),
        ...(model ? { model } : {})
      })

      const serverQuizId = data?.quiz?.id
      const rawQuestions = Array.isArray(data?.questions) ? data.questions : []

      return {
        quizId: serverQuizId != null ? String(serverQuizId) : `quiz_${Date.now()}`,
        serverQuizId: typeof serverQuizId === "number" ? serverQuizId : undefined,
        mediaId: documentId,
        questions: rawQuestions.map((q) => {
          const opts =
            Array.isArray(q.options) && q.options.length > 0
              ? q.options.map(String)
              : q.question_type === "true_false"
                ? ["True", "False"]
                : undefined
          return {
            id: q.id,
            question: q.question_text || "",
            options: opts,
            correctAnswer: resolveCorrectAnswer(q.correct_answer, opts, q.question_type),
            explanation: q.explanation ?? undefined
          }
        }),
        generatedAt: data?.quiz?.created_at || new Date().toISOString()
      }
    },
    onSuccess: async (data) => {
      queryClient.setQueryData(["document-quiz", documentId], data)
      if (documentId) {
        const historyId = await saveQuizToHistory({
          documentId,
          quiz: data,
          answers: {},
          createdAt: Date.now()
        })
        queryClient.setQueryData(["document-quiz-history-id", documentId], historyId)
      }
    }
  })

  // Reset transient mutation state when switching documents
  useEffect(() => {
    generateMutation.reset()
  }, [documentId]) // eslint-disable-line react-hooks/exhaustive-deps

  const { data: cachedQuiz } = useQuery<QuizResponse | null>({
    queryKey: ["document-quiz", documentId],
    queryFn: () => null,
    enabled: false,
    staleTime: Infinity
  })

  const historyId = queryClient.getQueryData<number>(["document-quiz-history-id", documentId])

  const persistAnswer = useCallback(
    (answers: Record<number, string>, score?: number, completedAt?: number) => {
      if (historyId && historyId > 0) {
        updateQuizAnswers(historyId, answers, score, completedAt)
      }
    },
    [historyId]
  )

  return {
    quiz: (generateMutation.data?.mediaId === documentId ? generateMutation.data : null) || cachedQuiz || null,
    isGenerating: generateMutation.isPending,
    error: generateMutation.error,
    historyId: historyId ?? null,

    generateQuiz: (options?: QuizGenerationOptions) => generateMutation.mutate(options),
    clearQuiz: () => {
      generateMutation.reset()
      queryClient.removeQueries({ queryKey: ["document-quiz", documentId] })
      queryClient.removeQueries({ queryKey: ["document-quiz-history-id", documentId] })
    },
    loadQuiz: (quiz: QuizResponse, entryId?: number) => {
      generateMutation.reset()
      queryClient.setQueryData(["document-quiz", documentId], quiz)
      if (entryId) {
        queryClient.setQueryData(["document-quiz-history-id", documentId], entryId)
      }
    },
    persistAnswer,
    reset: generateMutation.reset
  }
}

export const QUESTION_TYPE_INFO: Record<QuestionType, { label: string; description: string }> = {
  multiple_choice: {
    label: "Multiple Choice",
    description: "Questions with 4 options, one correct answer"
  },
  true_false: {
    label: "True/False",
    description: "Statement verification questions"
  },
  short_answer: {
    label: "Short Answer",
    description: "Fill-in-the-blank and concise response checks"
  },
  mixed: {
    label: "Mixed",
    description: "A variety of question types"
  }
}

export const DIFFICULTY_INFO: Record<DifficultyLevel, { label: string; description: string }> = {
  easy: {
    label: "Easy",
    description: "Basic comprehension questions"
  },
  medium: {
    label: "Medium",
    description: "Questions requiring understanding and analysis"
  },
  hard: {
    label: "Hard",
    description: "Complex questions requiring synthesis"
  }
}

export function useQuizHistory(documentId: number | null) {
  const [history, setHistory] = useState<QuizHistoryEntry[]>([])
  const [isLoading, setIsLoading] = useState(false)

  const loadHistory = useCallback(async () => {
    if (!documentId) {
      setHistory([])
      return
    }
    setIsLoading(true)
    try {
      const entries = await getQuizHistory(documentId)
      setHistory(entries)
    } catch {
      setHistory([])
    } finally {
      setIsLoading(false)
    }
  }, [documentId])

  useEffect(() => {
    loadHistory()
  }, [loadHistory])

  return { history, isLoading, refresh: loadHistory }
}

export default useDocumentQuiz
