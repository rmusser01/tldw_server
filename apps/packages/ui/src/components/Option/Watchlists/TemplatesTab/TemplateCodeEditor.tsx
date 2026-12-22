import React, {
  Component,
  Suspense,
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react"
import type { ReactNode } from "react"
import type { Monaco, OnMount } from "@monaco-editor/react"
import { LoadingState } from "@/components/ui/feedback/LoadingState"

type LazyMonacoComponent = React.ComponentType<
  React.ComponentProps<typeof import("@monaco-editor/react").default> & {
    onUnavailable?: () => void
  }
>

const Monaco = React.lazy(async (): Promise<{ default: LazyMonacoComponent }> => {
  const mod = await import("@monaco-editor/react")
  const hasLoader = typeof (mod as { loader?: { config?: unknown } }).loader?.config === "function"
  const hasLocalMonaco =
    typeof window !== "undefined" &&
    Boolean((window as typeof window & { monaco?: unknown }).monaco)
  if (typeof window !== "undefined" && hasLoader && !hasLocalMonaco) {
    const UnavailableFallbackTrigger: LazyMonacoComponent = ({ onUnavailable }) => {
      useEffect(() => {
        onUnavailable?.()
      }, [onUnavailable])
      return null
    }
    return { default: UnavailableFallbackTrigger }
  }
  return { default: mod.default as LazyMonacoComponent }
})

const MonacoLoading = ({ height }: { height: number | string }) => (
  <LoadingState
    mode="spinner"
    size="sm"
    label="Loading editor…"
    className="justify-center rounded border border-border bg-bg p-4 text-xs text-text-muted"
    style={{ height }}
  />
)

/** Error boundary that catches Monaco load/render failures and triggers fallback. */
class MonacoErrorBoundary extends Component<
  { onError: () => void; children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false }
  static getDerivedStateFromError() {
    return { hasError: true }
  }
  componentDidCatch() {
    this.props.onError()
  }
  render() {
    if (this.state.hasError) return null
    return this.props.children
  }
}

export interface TemplateCodeEditorHandle {
  insertSnippet: (snippet: string) => void
  getValue: () => string
}

interface TemplateCodeEditorProps {
  value: string
  onChange: (value: string) => void
  format: "md" | "html"
  height?: number | string
  readOnly?: boolean
  validationErrors?: Array<{ line?: number | null; column?: number | null; message: string }>
}

const readIsDarkMode = (): boolean =>
  typeof document !== "undefined" &&
  (document.documentElement.classList.contains("dark") ||
    document.documentElement.classList.contains("theme-dark"))

export const TemplateCodeEditor = forwardRef<TemplateCodeEditorHandle, TemplateCodeEditorProps>(
  ({ value, onChange, format, height = 400, readOnly, validationErrors }, ref) => {
    const editorRef = useRef<Parameters<OnMount>[0] | null>(null)
    const monacoRef = useRef<Monaco | null>(null)
    const textareaRef = useRef<HTMLTextAreaElement | null>(null)
    const [useFallback, setUseFallback] = useState(false)
    const [isDarkMode, setIsDarkMode] = useState<boolean>(readIsDarkMode)

    useEffect(() => {
      if (typeof document === "undefined" || typeof MutationObserver === "undefined") return
      const syncTheme = () => setIsDarkMode(readIsDarkMode())
      syncTheme()
      const observer = new MutationObserver(syncTheme)
      observer.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["class"]
      })
      return () => observer.disconnect()
    }, [])

    useImperativeHandle(ref, () => ({
      insertSnippet: (snippet: string) => {
        const editor = editorRef.current
        if (!editor) {
          const textarea = textareaRef.current
          if (textarea) {
            const start = textarea.selectionStart ?? value.length
            const end = textarea.selectionEnd ?? value.length
            const nextValue = `${value.slice(0, start)}${snippet}${value.slice(end)}`
            onChange(nextValue)
            const nextCaret = start + snippet.length
            if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
              window.requestAnimationFrame(() => {
                textarea.focus()
                textarea.setSelectionRange(nextCaret, nextCaret)
              })
            }
            return
          }
          // Fallback: append
          onChange(value + (value.endsWith("\n") ? "" : "\n") + snippet)
          return
        }
        const selection = editor.getSelection()
        const position = selection ? selection.getStartPosition() : editor.getPosition()
        if (position) {
          editor.executeEdits("snippet", [
            {
              range: {
                startLineNumber: position.lineNumber,
                startColumn: position.column,
                endLineNumber: position.lineNumber,
                endColumn: position.column,
              },
              text: snippet,
              forceMoveMarkers: true,
            },
          ])
          editor.focus()
        }
      },
      getValue: () => {
        return editorRef.current?.getValue() ?? value
      },
    }))

    // Update validation markers
    useEffect(() => {
      const monaco = monacoRef.current
      const editor = editorRef.current
      if (!monaco || !editor) return
      const model = editor.getModel()
      if (!model) return

      const markers = (validationErrors || []).map((err) => ({
        severity: monaco.MarkerSeverity.Error,
        startLineNumber: err.line ?? 1,
        startColumn: err.column ?? 1,
        endLineNumber: err.line ?? 1,
        endColumn: err.column ? err.column + 20 : 1000,
        message: err.message,
      }))
      monaco.editor.setModelMarkers(model, "template-validation", markers)
    }, [validationErrors])

    const handleEditorChange = useCallback(
      (v?: string) => {
        onChange(v ?? "")
      },
      [onChange],
    )

    const handleEditorMount = useCallback<OnMount>(
      (editor, monaco) => {
        editorRef.current = editor
        monacoRef.current = monaco
      },
      [],
    )

    const handleError = useCallback(() => {
      setUseFallback(true)
    }, [])

    if (useFallback) {
      return (
        <div className="space-y-1.5">
          <textarea
            ref={textareaRef}
            aria-label="Template code editor"
            data-testid="template-code-fallback-editor"
            spellCheck={false}
            className="w-full rounded-md border border-border bg-bg p-3 font-mono text-sm text-text shadow-sm focus-visible:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
            style={{ height, resize: "vertical" }}
            value={value}
            readOnly={readOnly}
            onChange={(e) => onChange(e.target.value)}
            placeholder="Enter Jinja2 template…"
          />
          {validationErrors && validationErrors.length > 0 && (
            <ul className="space-y-0.5 text-xs text-danger" role="alert">
              {validationErrors.map((err, idx) => (
                <li key={`${err.line ?? 0}-${err.column ?? 0}-${idx}`}>
                  {err.line ? `Line ${err.line}: ` : ""}
                  {err.message}
                </li>
              ))}
            </ul>
          )}
        </div>
      )
    }

    const language = format === "html" ? "html" : "markdown"
    const theme = isDarkMode ? "vs-dark" : "light"

    return (
      <MonacoErrorBoundary onError={handleError}>
        <Suspense fallback={<MonacoLoading height={height} />}>
          <Monaco
            defaultLanguage={language}
            language={language}
            value={value}
            onChange={handleEditorChange}
            height={height}
            theme={theme as string}
            onUnavailable={handleError}
            options={{
              readOnly: !!readOnly,
              minimap: { enabled: false },
              scrollBeyondLastLine: false,
              wordWrap: "on",
              fontSize: 13,
              lineNumbers: "on",
              renderLineHighlight: "line",
              tabSize: 2,
              bracketPairColorization: { enabled: true },
              autoClosingBrackets: "always",
              suggest: { showWords: false },
            }}
            onMount={handleEditorMount}
          />
        </Suspense>
      </MonacoErrorBoundary>
    )
  },
)

TemplateCodeEditor.displayName = "TemplateCodeEditor"

export default TemplateCodeEditor
