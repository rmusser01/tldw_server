import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useDocumentQuiz } from "../useDocumentQuiz"

const quizzesMock = vi.hoisted(() => ({
  generateQuiz: vi.fn()
}))

vi.mock("@/services/quizzes", () => ({
  generateQuiz: quizzesMock.generateQuiz
}))

vi.mock("@/hooks/chat/useSelectedModel", () => ({
  useSelectedModel: () => ({ selectedModel: "openai/gpt-4o-mini" })
}))

vi.mock("@/utils/resolve-api-provider", () => ({
  parseProviderQualifiedModelSelection: (raw: string) => ({
    raw,
    provider: "openai",
    modelId: raw.includes("/") ? raw.split("/")[1] : raw,
    isProviderQualified: true
  })
}))

vi.mock("../offlineQueue", () => ({
  saveQuizToHistory: vi.fn().mockResolvedValue(undefined),
  updateQuizAnswers: vi.fn().mockResolvedValue(undefined),
  getQuizHistory: vi.fn().mockResolvedValue([])
}))

describe("useDocumentQuiz canonical Quizzes API wiring (ADR-146)", () => {
  const createWrapper = () => {
    const queryClient = new QueryClient({
      defaultOptions: { mutations: { retry: false } }
    })
    return ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    )
  }

  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("calls canonical quizzes service with mapped question_types and normalizes response", async () => {
    quizzesMock.generateQuiz.mockResolvedValue({
      quiz: { id: 99, name: "Generated Quiz" },
      questions: [
        {
          id: 1,
          question_type: "multiple_choice",
          question_text: "What is 2 + 2?",
          options: ["3", "4", "5"],
          correct_answer: 1,
          explanation: "Basic arithmetic."
        },
        {
          id: 2,
          question_type: "fill_blank",
          question_text: "Capital of France?",
          correct_answer: "Paris",
          explanation: "Paris is the capital."
        }
      ]
    })

    const { result } = renderHook(() => useDocumentQuiz(42), {
      wrapper: createWrapper()
    })

    act(() => {
      result.current.generateQuiz({
        numQuestions: 2,
        questionType: "mixed",
        difficulty: "medium"
      })
    })

    await waitFor(() => expect(result.current.quiz).not.toBeNull())

    expect(quizzesMock.generateQuiz).toHaveBeenCalledWith(
      expect.objectContaining({
        media_id: 42,
        num_questions: 2,
        question_types: ["multiple_choice", "true_false", "fill_blank"],
        difficulty: "medium",
        model: "gpt-4o-mini",
        api_provider: "openai"
      })
    )
    expect(result.current.quiz?.serverQuizId).toBe(99)
    expect(result.current.quiz?.questions[0]).toMatchObject({
      question: "What is 2 + 2?",
      correctAnswer: "4",
      explanation: "Basic arithmetic."
    })
    expect(result.current.quiz?.questions[1]).toMatchObject({
      question: "Capital of France?",
      correctAnswer: "Paris"
    })
  })

  it("resets active quiz state when switching documents", async () => {
    quizzesMock.generateQuiz.mockResolvedValue({
      quiz: { id: 7 },
      questions: [
        {
          question_type: "true_false",
          question_text: "Sky is blue.",
          options: ["True", "False"],
          correct_answer: 0
        }
      ]
    })

    const { result, rerender } = renderHook(
      ({ mediaId }: { mediaId: number | null }) => useDocumentQuiz(mediaId),
      { initialProps: { mediaId: 10 }, wrapper: createWrapper() }
    )

    act(() => {
      result.current.generateQuiz({
        numQuestions: 1,
        questionType: "true_false",
        difficulty: "easy"
      })
    })

    await waitFor(() => expect(result.current.quiz).not.toBeNull())
    rerender({ mediaId: 20 })
    await waitFor(() => expect(result.current.quiz).toBeNull())
  })
})
