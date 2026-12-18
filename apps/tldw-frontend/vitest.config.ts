import { defineConfig } from 'vitest/config';
import path from 'path';
import react from '@vitejs/plugin-react';

import {
  reportOnlyCoverage,
  sharedUiAliases,
  sharedUiTestFiles,
  webUiPackageAliases,
  webUiShimAliases
} from '../scripts/vitest-shared.mjs';

type VitestConfig = Extract<Parameters<typeof defineConfig>[0], { plugins?: unknown }>;
const reactPlugins = react() as unknown as VitestConfig['plugins'];

export default defineConfig({
  plugins: reactPlugins,
  resolve: {
    alias: {
      ...sharedUiAliases,
      '@web': path.resolve(__dirname, '.'),
      ...webUiPackageAliases(['pa-tesseract.js', '@tanstack/react-virtual']),
      ...webUiShimAliases,
      'react-router-dom': path.resolve(
        __dirname,
        '../packages/ui/node_modules/react-router-dom'
      ),
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./vitest.setup.ts'],
    include: [
      '**/__tests__/**/*.test.{ts,tsx}',
      '**/__tests__/**/*.spec.{ts,tsx}',
      ...sharedUiTestFiles,
    ],
    exclude: ['**/node_modules/**', '**/.next*/**', 'dist/**', 'build/**', 'pages/**'],
    coverage: reportOnlyCoverage(
      ['components/**/*.{ts,tsx}', 'hooks/**/*.{ts,tsx}', 'lib/**/*.{ts,tsx}'],
      ['**/__tests__/**', '**/*.d.ts']
    ),
  },
});
