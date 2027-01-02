import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

import {
  sharedUiAliases,
  sharedUiTestFiles,
  webUiPackageAliases
} from '../scripts/vitest-shared.mjs'

type VitestConfig = Extract<Parameters<typeof defineConfig>[0], { plugins?: unknown }>
const reactPlugins = react() as unknown as VitestConfig['plugins']

export default defineConfig({
  plugins: reactPlugins,
  resolve: {
    alias: {
      ...sharedUiAliases,
      // Ensure testing libraries resolve from tldw-frontend for packages/ui tests
      ...webUiPackageAliases([
        '@testing-library/react',
        '@testing-library/jest-dom',
        '@testing-library/user-event'
      ])
    }
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./vitest.extension.setup.ts'],
    include: [...sharedUiTestFiles],
    exclude: ['node_modules/**', 'dist/**', 'build/**']
  }
})
