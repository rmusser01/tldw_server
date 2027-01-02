/** Standalone synthetic demo only. Never mount this fixture in the product. */
import React, { useState } from "react"
import { createRoot } from "react-dom/client"
import i18n from "i18next"
import { initReactI18next } from "react-i18next"
import { ReviewChanges } from "../StudioPane/ReviewChanges"
import { exampleReview } from "./review-changes-fixture"

void i18n.use(initReactI18next).init({ lng: "en", resources: { en: { playground: {} } }, initImmediate: false })

function Demo() {
  const [attempt, setAttempt] = useState(0)
  const [changed, setChanged] = useState(false)
  const input = exampleReview()
  if (changed) input.proposal.passages[1].sourceVersion = "2"

  return (
    <main className="mx-auto max-w-2xl px-4 py-6 sm:py-10">
      <header className="mb-5 flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-base font-semibold">Review changes</h1>
        <span className="text-sm text-text-muted">Studio prototype · Fictional studies</span>
      </header>
      <div className="rounded-lg border border-border bg-surface p-5 sm:p-8">
        <ReviewChanges key={attempt} {...input} recheck={async () => changed ? null : exampleReview()} />
      </div>
      <footer className="mt-3 flex flex-wrap items-center gap-x-5 text-sm">
        <button type="button" disabled={changed} onClick={() => setChanged(true)}
          className="min-h-11 underline underline-offset-4 disabled:no-underline">
          {changed ? "Second source changed" : "Simulate a source change"}
        </button>
        <button type="button" className="min-h-11 underline underline-offset-4"
          onClick={() => { setChanged(false); setAttempt(value => value + 1) }}>Reset example</button>
      </footer>
    </main>
  )
}

createRoot(document.getElementById("root")!).render(<Demo />)
