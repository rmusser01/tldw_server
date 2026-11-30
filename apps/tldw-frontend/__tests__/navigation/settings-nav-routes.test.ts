import { existsSync } from "node:fs"
import { join } from "node:path"
import { expect, it } from "vitest"
import { getSettingsNavGroups } from "@/components/Layouts/settings-nav"

const pages = join(__dirname, "../../pages")

it("resolves every Settings navigation destination to a Next page", () => {
  // Before capability discovery the menu includes every gated destination.
  const destinations = getSettingsNavGroups().flatMap(group => group.items.map(item => item.to))
  expect(destinations).toContain("/settings/data")
  const missing = destinations.filter(destination => {
    const route = join(pages, destination)
    return !existsSync(`${route}.tsx`) && !existsSync(join(route, "index.tsx"))
  })
  expect(missing).toEqual([])
})
