import type { ExtraProps } from "react-markdown"

type HastElement = NonNullable<ExtraProps["node"]>
type HastParent = Pick<HastElement, "children">

const firstElement = (parent: HastParent): HastElement | undefined =>
  parent.children.find(
    (child): child is HastElement => child.type === "element"
  )

/**
 * Tags each task-list checkbox with `data-source-line`: the line its list item
 * starts on, counted from 1 in the Markdown string that was parsed. A tight
 * item holds the checkbox directly; a loose item holds it in its first <p>.
 */
export const rehypeTaskSourceLines = () => (tree: HastParent) => {
  const visit = (parent: HastParent) => {
    for (const child of parent.children) {
      if (child.type !== "element") continue
      const className = child.properties.className
      const line = child.position?.start.line
      if (
        child.tagName === "li" &&
        line &&
        Array.isArray(className) &&
        className.includes("task-list-item")
      ) {
        const head = firstElement(child)
        const checkbox = head?.tagName === "p" ? firstElement(head) : head
        if (checkbox?.tagName === "input") {
          checkbox.properties.dataSourceLine = line
        }
      }
      visit(child)
    }
  }
  visit(tree)
}
