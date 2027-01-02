import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it } from "vitest"
import { FontSizeProvider, useFontSize } from "@/context/FontSizeProvider"
import { Storage } from "@plasmohq/storage"

const storage = new Storage()
const key = "font-size-scale"

function AppearanceControls() {
  const { scale, increase, reset } = useFontSize()
  return (
    <>
      <output>{scale.toFixed(1)}</output>
      <button onClick={increase}>Increase</button>
      <button onClick={reset}>Reset</button>
    </>
  )
}

afterEach(async () => {
  await storage.remove(key)
})

it("scales the prose container and keeps descendants relative to that container", async () => {
  await storage.set(key, 1.5)
  const { container } = render(
    <FontSizeProvider>
      <article className="prose">
        <blockquote><p><code>Quoted code</code></p></blockquote>
        <pre className="text-sm"><code>Fenced code</code></pre>
        <ul><li><ol><li>Nested list</li></ol></li></ul>
        <h1>Heading</h1><h2>Subheading</h2><h3>Section</h3><h4>Detail</h4>
        <figure><figcaption>Caption</figcaption></figure>
      </article>
    </FontSizeProvider>
  )
  const rootStyle = document.documentElement.style
  await waitFor(() => expect(rootStyle.getPropertyValue("--font-scale")).toBe("1.5"))
  // jsdom doesn't resolve inherited rem/em calculations to pixels. Check the
  // actual cascade the mounted provider supplies for each markup element.
  const sheet = document.querySelector<HTMLStyleElement>("#font-scale-styles")!.sheet!
  const rules = Array.from(sheet.cssRules).filter((rule): rule is CSSStyleRule => "selectorText" in rule)
  const fontSize = (selector: string) => {
    const element = container.querySelector(selector)!
    const rule = rules.filter(entry => element.matches(entry.selectorText)).at(-1)
    return rule?.style.getPropertyValue("font-size")
  }
  expect(fontSize(".prose")).toContain("var(--font-scale)")
  expect(fontSize("pre")).toContain("var(--font-scale)")
  expect(fontSize("pre code")).toBeUndefined()
  for (const tag of ["blockquote", "p", "ul", "ol", "h4"]) {
    expect(fontSize(tag), tag).toBe("1em")
  }
  for (const [tag, ratio] of [["code", "0.875em"], ["figcaption", "0.875em"], ["h1", "2.25em"], ["h2", "1.5em"], ["h3", "1.25em"]]) {
    expect(fontSize(tag), tag).toBe(ratio)
  }
})

it("applies a live change, restores the stored value on remount and resets the scale", async () => {
  await storage.set(key, 1.4)
  const mount = () => render(<FontSizeProvider><AppearanceControls /></FontSizeProvider>)
  const first = mount()
  await screen.findByText("1.4")
  fireEvent.click(screen.getByRole("button", { name: "Increase" }))
  await screen.findByText("1.5")
  expect(await storage.get<number>(key)).toBeCloseTo(1.5)
  first.unmount()
  mount()
  await screen.findByText("1.5")
  fireEvent.click(screen.getByRole("button", { name: "Reset" }))
  await screen.findByText("1.0")
  expect(document.documentElement.style.getPropertyValue("--font-scale")).toBe("1")
})
