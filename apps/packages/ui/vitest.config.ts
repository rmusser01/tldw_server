import path from "path"
import { createRequire } from "node:module"
import { defineConfig } from "vitest/config"

const require = createRequire(import.meta.url)

export default defineConfig({
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
      "~": path.resolve(__dirname, "./src"),
      // Legacy route copies use these packages through Next's runtime shims.
      // Resolve the shared UI instances when exercising both routes in Vitest.
      "react-router-dom": require.resolve("react-router-dom"),
      "@plasmohq/storage/hook": require.resolve("@plasmohq/storage/hook"),
      "@plasmohq/storage": require.resolve("@plasmohq/storage"),
      "wxt/browser": require.resolve("wxt/browser"),
      "pa-tesseract.js": path.resolve(__dirname, "../../tldw-frontend/node_modules/pa-tesseract.js"),
      "@tanstack/react-virtual": path.resolve(__dirname, "../../tldw-frontend/node_modules/@tanstack/react-virtual/dist/esm/index.js")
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
    coverage: {
      provider: "v8",
      reporter: ["text-summary", "json-summary"],
      include: ["src/**/*.{ts,tsx}"],
      exclude: ["src/**/__tests__/**", "src/**/*.d.ts"],
      // Report-only (no thresholds): pre-existing test failures must not
      // suppress the summary, since vitest v8's default is to skip the
      // coverage report when any test fails (audit F4).
      reportOnFailure: true,
    },
  }
})
