import { Highlight } from "prism-react-renderer"

import { resolveTheme, safeLanguage } from "@/utils/code-theme"

type HighlightedCodeProps = {
  value: string
  language: string
  codeTheme: string
  className: string
  lineNumberPadding?: "pr-3" | "pr-4"
}

export function HighlightedCode({
  value,
  language,
  codeTheme,
  className,
  lineNumberPadding = "pr-4"
}: HighlightedCodeProps) {
  return (
    <Highlight
      code={value}
      language={safeLanguage(language)}
      theme={resolveTheme(codeTheme || "dracula")}>
      {({ className: highlightClassName, style, tokens, getLineProps, getTokenProps }) => (
        <pre
          className={`${highlightClassName} ${className}`}
          style={{ ...style, fontFamily: "var(--font-mono)" }}>
          <code className="table w-full [font:inherit]">
            {tokens.map((line, lineIndex) => (
              <span key={lineIndex} {...getLineProps({ line })} className="table-row">
                <span
                  aria-hidden="true"
                  className={`table-cell w-px min-w-[2ch] select-none text-right text-xs text-text-subtle ${lineNumberPadding}`}>
                  {lineIndex + 1}
                </span>
                <span className="table-cell whitespace-pre">
                  {line.map((token, tokenIndex) => (
                    <span key={tokenIndex} {...getTokenProps({ token })} />
                  ))}
                </span>
              </span>
            ))}
          </code>
        </pre>
      )}
    </Highlight>
  )
}
