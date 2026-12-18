import React, { useState, useCallback, useEffect } from "react"
import { useTranslation } from "react-i18next"
import {
  Empty,
  Spin,
  Button,
  Segmented,
  Select,
  Input,
  InputNumber,
  Radio,
  Space,
  Tag,
  message
} from "antd"
import {
  HelpCircle,
  GraduationCap,
  Check,
  X,
  RotateCcw,
  Download,
  ExternalLink,
  Layers,
  BookOpen
} from "lucide-react"
import { SafeLink as Link } from "../utils/safeRouter"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import {
  useDocumentQuiz,
  useQuizHistory,
  QUESTION_TYPE_INFO,
  DIFFICULTY_INFO,
  type QuestionType,
  type DifficultyLevel,
  type QuizQuestion
} from "@/hooks/document-workspace/useDocumentQuiz"

/**
 * Individual question display with answer reveal
 */
const QuestionCard: React.FC<{
  question: QuizQuestion
  index: number
  selectedAnswer: string | null
  showAnswer: boolean
  onAnswerChange: (index: number, answer: string) => void
  onCheckAnswer: (index: number) => void
  onReset: (index: number) => void
}> = ({
  question,
  index,
  selectedAnswer,
  showAnswer,
  onAnswerChange,
  onCheckAnswer,
  onReset
}) => {
  const { t } = useTranslation(["option", "common"])

  const isOpenEnded = !question.options || question.options.length === 0
  const isCorrect = isOpenEnded
    ? Boolean(
        selectedAnswer &&
          question.correctAnswer &&
          selectedAnswer.trim().toLowerCase() ===
            question.correctAnswer.trim().toLowerCase()
      )
    : selectedAnswer === question.correctAnswer
  const hasAnswered = selectedAnswer !== null && selectedAnswer.trim().length > 0

  const handleCheckAnswer = () => {
    onCheckAnswer(index)
  }

  const handleReset = () => {
    onReset(index)
  }

  return (
    <div className="rounded-lg border border-border p-4">
      {/* Question header */}
      <div className="mb-3 flex items-start gap-2">
        <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-medium text-primary">
          {index + 1}
        </span>
        <p className="text-sm font-medium leading-relaxed">{question.question}</p>
      </div>

      {/* Options for multiple choice */}
      {question.options && question.options.length > 0 && (
        <div className="mb-3 space-y-2 pl-8">
          <Radio.Group
            value={selectedAnswer}
            onChange={(e) => onAnswerChange(index, e.target.value)}
            disabled={showAnswer}
            className="w-full"
          >
            <Space orientation="vertical" className="w-full">
              {question.options.map((option, i) => {
                const isThisCorrect = option === question.correctAnswer
                const isSelected = selectedAnswer === option

                let className = "w-full rounded-lg border p-2.5 transition-colors"
                if (showAnswer) {
                  if (isThisCorrect) {
                    className += " border-success bg-success/10"
                  } else if (isSelected && !isThisCorrect) {
                    className += " border-danger bg-danger/10"
                  } else {
                    className += " border-border"
                  }
                } else {
                  className += isSelected
                    ? " border-primary bg-primary/5"
                    : " border-border hover:border-primary/50"
                }

                return (
                  <Radio
                    key={i}
                    value={option}
                    className={className}
                  >
                    <span className="text-sm">{option}</span>
                    {showAnswer && isThisCorrect && (
                      <Check className="ml-2 inline h-4 w-4 text-success" />
                    )}
                    {showAnswer && isSelected && !isThisCorrect && (
                      <X className="ml-2 inline h-4 w-4 text-danger" />
                    )}
                  </Radio>
                )
              })}
            </Space>
          </Radio.Group>
        </div>
      )}

      {/* For short-answer / open-ended questions, provide a response input before reveal */}
      {isOpenEnded && (
        <div className="mb-3 space-y-2 pl-8">
          <Input.TextArea
            value={selectedAnswer ?? ""}
            onChange={(e) => onAnswerChange(index, e.target.value)}
            disabled={showAnswer}
            placeholder={t(
              "option:documentWorkspace.shortAnswerPlaceholder",
              "Type your answer..."
            )}
            autoSize={{ minRows: 2, maxRows: 4 }}
          />
          {showAnswer && (
            <div className="rounded-lg border border-success bg-success/10 p-3">
              <p className="text-sm">
                <span className="font-medium">
                  {t("option:documentWorkspace.answer", "Answer:")}
                </span>{" "}
                {question.correctAnswer}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Actions */}
      <div className="flex items-center justify-between pl-8">
        {!showAnswer ? (
          <Button
            size="small"
            type="primary"
            onClick={handleCheckAnswer}
            disabled={!hasAnswered && !isOpenEnded}
          >
            {isOpenEnded && !hasAnswered
              ? t("option:documentWorkspace.revealAnswer", "Reveal Answer")
              : t("option:documentWorkspace.checkAnswer", "Check Answer")}
          </Button>
        ) : (
          <Button
            size="small"
            icon={<RotateCcw className="h-3.5 w-3.5" />}
            onClick={handleReset}
          >
            {t("option:documentWorkspace.tryAgain", "Try Again")}
          </Button>
        )}

        {showAnswer && hasAnswered && (
          <Tag color={isCorrect ? "success" : "error"}>
            {isCorrect
              ? t("option:documentWorkspace.correct", "Correct!")
              : t("option:documentWorkspace.incorrect", "Incorrect")}
          </Tag>
        )}
      </div>

      {/* Explanation */}
      {showAnswer && question.explanation && (
        <div className="mt-3 rounded-lg bg-surface2 p-3 pl-8">
          <p className="text-xs text-text-muted">
            <span className="font-medium">{t("option:documentWorkspace.explanation", "Explanation:")}</span>{" "}
            {question.explanation}
          </p>
        </div>
      )}
    </div>
  )
}

/**
 * QuizPanel - Generate and take quizzes from document content.
 *
 * Features:
 * - Configure question count, type, and difficulty
 * - Interactive quiz taking with answer checking
 * - Export quiz as JSON
 */
export const QuizPanel: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)

  // Quiz config state - persisted in localStorage
  const QUIZ_PREFS_KEY = "document-workspace-quiz-prefs"

  const loadPrefs = (): Record<string, unknown> | null => {
    try {
      const raw = localStorage.getItem(QUIZ_PREFS_KEY)
      if (raw) return JSON.parse(raw)
    } catch { /* noop */ }
    return null
  }

  const [savedPrefs] = useState(loadPrefs)
  const validQuestionTypes: QuestionType[] = ["multiple_choice", "true_false", "short_answer", "mixed"]
  const validDifficulties: DifficultyLevel[] = ["easy", "medium", "hard"]
  const [numQuestions, setNumQuestions] = useState<number>(
    typeof savedPrefs?.numQuestions === "number" ? savedPrefs.numQuestions : 5
  )
  const [questionType, setQuestionType] = useState<QuestionType>(
    validQuestionTypes.includes(savedPrefs?.questionType as QuestionType)
      ? (savedPrefs!.questionType as QuestionType)
      : "multiple_choice"
  )
  const [difficulty, setDifficulty] = useState<DifficultyLevel>(
    validDifficulties.includes(savedPrefs?.difficulty as DifficultyLevel)
      ? (savedPrefs!.difficulty as DifficultyLevel)
      : "medium"
  )
  const [showConfig, setShowConfig] = useState(true)

  // Persist preferences when they change
  React.useEffect(() => {
    try {
      localStorage.setItem(QUIZ_PREFS_KEY, JSON.stringify({ numQuestions, questionType, difficulty }))
    } catch { /* noop */ }
  }, [numQuestions, questionType, difficulty])

  const { quiz, isGenerating, error, generateQuiz, clearQuiz, loadQuiz, persistAnswer } = useDocumentQuiz(activeDocumentId)
  const { history: quizHistory, refresh: refreshHistory } = useQuizHistory(activeDocumentId)
  const [answers, setAnswers] = useState<Record<number, string>>({})
  const [revealedAnswers, setRevealedAnswers] = useState<Record<number, boolean>>({})

  // Reset local quiz state when switching documents
  useEffect(() => {
    setAnswers({})
    setRevealedAnswers({})
  }, [activeDocumentId])

  // Refresh quiz history when a newly generated quiz arrives
  useEffect(() => {
    if (quiz?.quizId) {
      refreshHistory()
    }
  }, [quiz?.quizId, refreshHistory])

  const persistProgress = useCallback((nextAnswers: Record<number, string>) => {
    if (!quiz) {
      persistAnswer(nextAnswers)
      return
    }

    const totalQuestions = quiz.questions.length
    const correctAnswers = Object.entries(nextAnswers).reduce((count, [idx, answer]) => (
      quiz.questions[Number(idx)]?.correctAnswer === answer ? count + 1 : count
    ), 0)
    const score = totalQuestions > 0
      ? Math.round((correctAnswers / totalQuestions) * 100)
      : undefined
    const completedAt = Object.keys(nextAnswers).length >= totalQuestions
      ? Date.now()
      : undefined

    persistAnswer(nextAnswers, score, completedAt)
    if (completedAt) {
      refreshHistory()
    }
  }, [quiz, persistAnswer, refreshHistory])

  const handleAnswerChange = useCallback((questionIndex: number, answer: string) => {
    setAnswers((prev) => {
      const next = { ...prev, [questionIndex]: answer }
      persistProgress(next)
      return next
    })
  }, [persistProgress])

  const handleCheckAnswer = useCallback((questionIndex: number) => {
    setRevealedAnswers((prev) => ({
      ...prev,
      [questionIndex]: true
    }))
  }, [])

  const handleResetAnswer = useCallback((questionIndex: number) => {
    setAnswers((prev) => {
      const next = { ...prev }
      delete next[questionIndex]
      persistProgress(next)
      return next
    })
    setRevealedAnswers((prev) => {
      const next = { ...prev }
      delete next[questionIndex]
      return next
    })
  }, [persistProgress])

  const handleGenerate = useCallback(() => {
    generateQuiz({
      numQuestions,
      questionType,
      difficulty
    })
    setShowConfig(false)
    setAnswers({})
    setRevealedAnswers({})
  }, [generateQuiz, numQuestions, questionType, difficulty])

  const handleNewQuiz = () => {
    clearQuiz()
    setShowConfig(true)
    setAnswers({})
    setRevealedAnswers({})
  }

  const handleExport = () => {
    if (!quiz) return

    const content = JSON.stringify(quiz, null, 2)
    const blob = new Blob([content], { type: "application/json" })
    const url = URL.createObjectURL(blob)
    const link = document.createElement("a")
    link.href = url
    link.download = `quiz_${quiz.quizId}.json`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    URL.revokeObjectURL(url)

    message.success(t("option:documentWorkspace.quizExported", "Quiz exported"))
  }

  // No document selected
  if (!activeDocumentId) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          image={<HelpCircle className="h-12 w-12 text-muted mx-auto mb-2" />}
          description={t(
            "option:documentWorkspace.noDocumentForQuiz",
            "Test your understanding with AI-generated questions from your document."
          )}
        />
      </div>
    )
  }

  // Loading state
  if (isGenerating) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 p-4">
        <Spin size="large" />
        <p className="text-sm text-text-muted">
          {t("option:documentWorkspace.generatingQuiz", "Generating quiz...")}
        </p>
      </div>
    )
  }

  // Error state
  if (error) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 p-4 text-center">
        <X className="h-10 w-10 text-danger" />
        <p className="text-sm text-danger">
          {error instanceof Error ? error.message : t("option:documentWorkspace.quizError", "Failed to generate quiz")}
        </p>
        <Button onClick={handleNewQuiz}>
          {t("common:tryAgain", "Try Again")}
        </Button>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      {/* Configuration or quiz display */}
      {!quiz ? (
        // Config panel
        <div className="flex-1 overflow-y-auto p-4">
          <div className="mb-4 flex items-center gap-2">
            <GraduationCap className="h-5 w-5 text-primary" />
            <h3 className="font-medium">
              {t("option:documentWorkspace.studyAndQuiz", "Study & Quick Quiz")}
            </h3>
          </div>

          <div className="space-y-4">
            {/* Number of questions */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-text-muted">
                {t("option:documentWorkspace.numQuestions", "Number of Questions")}
              </label>
              <InputNumber
                min={1}
                max={20}
                value={numQuestions}
                onChange={(v) => setNumQuestions(v || 5)}
                className="w-full"
              />
            </div>

            {/* Question type */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-text-muted">
                {t("option:documentWorkspace.questionType", "Question Type")}
              </label>
              <Select
                aria-label={t("option:documentWorkspace.questionType", "Question Type")}
                value={questionType}
                onChange={(v) => setQuestionType(v as QuestionType)}
                options={Object.entries(QUESTION_TYPE_INFO).map(([key, info]) => ({
                  value: key as QuestionType,
                  label: info.label
                }))}
                size="small"
                className="w-full"
              />
              <p className="mt-1 text-[11px] text-text-muted">
                {QUESTION_TYPE_INFO[questionType].description}
              </p>
            </div>

            {/* Difficulty */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-text-muted">
                {t("option:documentWorkspace.difficulty", "Difficulty")}
              </label>
              <Segmented
                value={difficulty}
                onChange={(v) => setDifficulty(v as DifficultyLevel)}
                options={Object.entries(DIFFICULTY_INFO).map(([key, info]) => ({
                  value: key,
                  label: info.label
                }))}
                block
                size="small"
              />
              <p className="mt-1 text-[11px] text-text-muted">
                {DIFFICULTY_INFO[difficulty].description}
              </p>
            </div>

            {/* Generate button */}
            <Button
              type="primary"
              icon={<GraduationCap className="h-4 w-4" />}
              onClick={handleGenerate}
              className="w-full"
            >
              {t("option:documentWorkspace.generateQuizAction", "Generate Quiz")}
            </Button>

            {/* Study ecosystem handoffs (ADR-144 & ADR-146 Decision 3B) */}
            {activeDocumentId != null && (
              <div className="border-t border-border pt-3">
                <div className="mb-2 text-xs font-medium text-text-muted">
                  {t("option:documentWorkspace.studyToolsHandoff", "Study Tools")}
                </div>
                <div className="flex flex-wrap gap-2">
                  <Link
                    to={`/quiz?media_id=${encodeURIComponent(String(activeDocumentId))}`}
                    className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2"
                  >
                    <ExternalLink className="h-3.5 w-3.5 text-primary" />
                    {t("option:documentWorkspace.openQuizStudio", "Quiz Studio")}
                  </Link>
                  <Link
                    to={`/flashcards?tab=create&media_id=${encodeURIComponent(String(activeDocumentId))}`}
                    className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2"
                  >
                    <Layers className="h-3.5 w-3.5 text-primary" />
                    {t("option:documentWorkspace.createFlashcards", "Flashcards")}
                  </Link>
                  <Link
                    to="/flashcards?tab=study-packs"
                    className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2"
                  >
                    <BookOpen className="h-3.5 w-3.5 text-primary" />
                    {t("option:documentWorkspace.studyPacks", "Study Packs")}
                  </Link>
                </div>
              </div>
            )}

            {/* Quiz History */}
            {quizHistory.length > 0 && (
              <div className="border-t border-border pt-4">
                <h4 className="mb-2 text-xs font-medium text-text-muted">
                  {t("option:documentWorkspace.quizHistory", "Previous Quizzes")}
                </h4>
                <div className="max-h-40 space-y-2 overflow-y-auto">
                  {quizHistory.slice(0, 5).map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      className="w-full rounded-lg border border-border p-2 text-left transition-colors hover:border-primary/50"
                      onClick={() => {
                        loadQuiz(entry.quiz, entry.id)
                        setAnswers(entry.answers || {})
                        setRevealedAnswers(
                          Object.fromEntries(
                            Object.keys(entry.answers || {}).map((key) => [Number(key), true])
                          )
                        )
                        setShowConfig(false)
                      }}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-xs text-text-muted">
                          {entry.quiz.questions.length} {t("option:documentWorkspace.questions", "questions")}
                        </span>
                        {entry.score !== undefined && (
                          <Tag color={entry.score >= 70 ? "success" : entry.score >= 40 ? "warning" : "error"} className="m-0">
                            {entry.score}%
                          </Tag>
                        )}
                      </div>
                      <div className="mt-1 text-[10px] text-text-muted">
                        {new Date(entry.createdAt).toLocaleDateString(undefined, {
                          month: "short",
                          day: "numeric",
                          hour: "2-digit",
                          minute: "2-digit"
                        })}
                        {!entry.completedAt && (
                          <span className="ml-2 text-primary">
                            {t("option:documentWorkspace.resumeQuiz", "Resume")}
                          </span>
                        )}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        // Quiz display
        <>
          {/* Header */}
          <div className="flex items-center justify-between border-b border-border p-3">
            <div>
              <p className="text-sm font-medium">
                {quiz.questions.length} {t("option:documentWorkspace.questions", "questions")}
              </p>
              <p className="text-xs text-text-muted">
                {t("option:documentWorkspace.generatedAt", "Generated")} {new Date(quiz.generatedAt).toLocaleString()}
              </p>
            </div>
            <div className="flex items-center gap-1">
              <Link
                to={
                  quiz.serverQuizId != null
                    ? `/quiz?quizId=${encodeURIComponent(String(quiz.serverQuizId))}`
                    : `/quiz?media_id=${encodeURIComponent(String(activeDocumentId))}`
                }
                className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium text-primary hover:bg-primary/5"
                title={t("option:documentWorkspace.openInQuiz", "Open in Quiz Studio")}
              >
                <ExternalLink className="h-3.5 w-3.5" />
                <span>{t("option:documentWorkspace.openInQuizShort", "Quiz")}</span>
              </Link>
              <Link
                to={`/flashcards?tab=create&media_id=${encodeURIComponent(String(activeDocumentId))}`}
                className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium text-primary hover:bg-primary/5"
                title={t("option:documentWorkspace.openInFlashcards", "Create Flashcards")}
              >
                <ExternalLink className="h-3.5 w-3.5" />
                <span>{t("option:documentWorkspace.openInFlashcardsShort", "Flashcards")}</span>
              </Link>
              <Button
                size="small"
                type="text"
                aria-label={t("option:documentWorkspace.exportQuiz", "Export Quiz")}
                icon={<Download className="h-3.5 w-3.5" />}
                onClick={handleExport}
                title={t("option:documentWorkspace.exportQuiz", "Export Quiz")}
              />
              <Button
                size="small"
                icon={<RotateCcw className="h-3.5 w-3.5" />}
                onClick={handleNewQuiz}
              >
                {t("option:documentWorkspace.newQuiz", "New Quiz")}
              </Button>
            </div>
          </div>

          {/* Questions */}
          <div className="flex-1 overflow-y-auto p-3">
            <div className="space-y-4">
              {quiz.questions.map((q, i) => (
                <QuestionCard
                  key={i}
                  question={q}
                  index={i}
                  selectedAnswer={answers[i] ?? null}
                  showAnswer={Boolean(revealedAnswers[i])}
                  onAnswerChange={handleAnswerChange}
                  onCheckAnswer={handleCheckAnswer}
                  onReset={handleResetAnswer}
                />
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  )
}

export default QuizPanel
