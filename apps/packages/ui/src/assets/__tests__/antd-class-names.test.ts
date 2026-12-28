import { readFileSync } from "node:fs"
import { createRequire } from "node:module"
import { resolve } from "node:path"
import { describe, expect, it } from "vitest"

const require = createRequire(import.meta.url)
const antdCss = readFileSync(require.resolve("antd/dist/antd.css"), "utf8")
const known = new Set(antdCss.match(/ant-[a-z][a-z0-9-]*[a-z0-9]/g))
const src = resolve(__dirname, "../..")

// An Ant Design upgrade can rename these without any error; the layout just collapses.
describe("Ant Design class names our layouts depend on", () => {
  it.each([
    "components/DocumentWorkspace/DocumentWorkspacePage.tsx",
    "components/Option/ACPPlayground/index.tsx",
    "components/Option/Watchlists/AlertsTab/AlertRuleDrawer.tsx",
    "routes/sidepanel-agent.tsx",
    "../../../tldw-frontend/extension/routes/sidepanel-agent.tsx"
  ])("%s", (file) => {
    const used = [...readFileSync(resolve(src, file), "utf8").matchAll(/\[&_\.(ant-[a-z0-9-]+)\]/g)].map((match) => match[1])
    expect(used.length).toBeGreaterThan(0)
    expect(used.filter((name) => !known.has(name))).toEqual([])
  })

  it("text colours in the shared styles", () => {
    const styles = readFileSync(resolve(src, "assets/tailwind-shared.css"), "utf8")
    for (const name of ["ant-message-notice-title", "ant-select-content-has-value", "ant-select-content-has-search-value"]) {
      expect(styles).toContain(name)
      expect(known).toContain(name)
    }
  })
})
