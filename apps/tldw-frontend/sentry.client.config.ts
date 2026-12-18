import * as Sentry from "@sentry/nextjs"
import { scrubTokens } from "./lib/sentry-scrub"

const dsn = process.env.NEXT_PUBLIC_SENTRY_DSN

if (dsn) {
  Sentry.init({
    dsn,
    tracesSampleRate: 0.1,
    replaysSessionSampleRate: 0,
    replaysOnErrorSampleRate: 0,
    environment: process.env.NODE_ENV,
    // Mailed links carry ?token=: no event or breadcrumb sends it.
    beforeSend: scrubTokens,
    beforeSendTransaction: scrubTokens,
    beforeBreadcrumb: scrubTokens,
  })
}
