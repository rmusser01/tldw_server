// bun scripts/preview-radar-review.mjs > /tmp/radar-review.html
// Build an offline fixture without registering a Next route or importing a workspace store.
import { build } from "bun"
import { readFile } from "node:fs/promises"
import { resolve } from "node:path"
import postcss from "postcss"
import tailwindcss from "tailwindcss"
import config from "../tailwind.config.js"

const src = resolve(import.meta.dirname, "../../packages/ui/src")
const workspace = resolve(src, "components/Option/ResearchWorkspace")
const entry = resolve(workspace, "__tests__/review-changes-demo.tsx")
const bundle = await build({
  entrypoints: [entry],
  target: "browser",
  minify: true,
  define: { "process.env.NODE_ENV": '"production"' }
})
if (!bundle.success || bundle.outputs.length !== 1) throw new AggregateError(bundle.logs, "Demo build failed")
const script = await bundle.outputs[0].text()
const shared = await readFile(resolve(src, "assets/tailwind-shared.css"), "utf8")
const tokens = shared.match(/:root\s*\{[^}]+\}/)?.[0]
if (!tokens) throw new Error("Missing Studio theme tokens")
const content = [entry, resolve(workspace, "StudioPane/ReviewChanges.tsx"),
  { raw: '<body class="bg-bg text-text">', extension: "html" }]
const { css } = await postcss([tailwindcss({ ...config, content })])
  .process(`@tailwind base; ${tokens} @tailwind utilities;`, { from: undefined })

process.stdout.write(`<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Research Radar · Review changes</title><style>${css}</style></head>
<body class="bg-bg text-text"><div id="root"></div>
<script>${script.replace(/<\/script/gi, "<\\/script")}</script></body></html>`)
