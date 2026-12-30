import { createRequire } from "node:module"
import { defineConfig } from "vitest/config"

import {
  reportOnlyCoverage,
  uiSourceAliases,
  webUiPackageAliases
} from "../../scripts/vitest-shared.mjs"

const require = createRequire(import.meta.url)

export default defineConfig({
  resolve: {
    alias: {
      ...uiSourceAliases,
      // Legacy route copies use these packages through Next's runtime shims.
      // Resolve the shared UI instances when exercising both routes in Vitest.
      "react-router-dom": require.resolve("react-router-dom"),
      "@plasmohq/storage/hook": require.resolve("@plasmohq/storage/hook"),
      "@plasmohq/storage": require.resolve("@plasmohq/storage"),
      "wxt/browser": require.resolve("wxt/browser"),
      ...webUiPackageAliases(["pa-tesseract.js", "@tanstack/react-virtual"])
    }
  },
  test: {
    environment: "jsdom",
    maxWorkers: 2,
    // Match the required package shards for real AntD interaction suites.
    testTimeout: 15_000,
    restoreMocks: true,
    setupFiles: ["./vitest.setup.ts"],
    include: [
      "src/**/__tests__/**/*.test.{ts,tsx}",
      "src/**/__tests__/**/*.spec.{ts,tsx}"
    ],
    exclude: ["node_modules/**", "dist/**", "build/**"],
    coverage: reportOnlyCoverage(
      ["src/**/*.{ts,tsx}"],
      ["src/**/__tests__/**", "src/**/*.d.ts"]
    )
  }
})
