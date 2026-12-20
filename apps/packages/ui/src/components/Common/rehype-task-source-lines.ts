import type { ExtraProps } from "react-markdown"

type HastElement = NonNullable<ExtraProps["node"]>
type HastParent = Pick<HastElement, "children">
type HastContent = HastElement["children"][number]

const firstElement = (parent: HastParent): HastElement | undefined =>
  parent.children.find(
    (child): child is HastElement => child.type === "element"
  )

// An item's own text: a nested list holds tasks of its own.
const ownText = (node: HastContent): string => {
  if (node.type === "text") return node.value
  if (node.type !== "element" || node.tagName === "ul" || node.tagName === "ol") {
    return ""
  }
  return node.children.map(ownText).join("")
}

/**
 * Tags each task-list checkbox with `data-source-line`: the line its list item
 * starts on, counted from 1 in the Markdown string that was parsed. A tight
 * item holds the checkbox directly; a loose item holds it in its first <p>.
 * The checkbox is named like the notes checklist: "Task: <text>", or
 * "Task on line <N>" when the item has no text.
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
          const text = ownText(child).replace(/\s+/g, " ").trim()
          checkbox.properties.dataSourceLine = line
          checkbox.properties.ariaLabel = text
            ? `Task: ${text}`
            : `Task on line ${line}`
        }
      }
      visit(child)
    }
  }
  visit(tree)
}
