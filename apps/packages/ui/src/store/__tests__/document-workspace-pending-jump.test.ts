import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { useDocumentWorkspaceStore as store } from "../document-workspace"

const doc = (id: number) => ({ id, title: `Doc ${id}`, type: "pdf" as const })

beforeEach(() => store.getState().reset())
afterEach(() => store.getState().reset())

// A linked open (open=42&page=7) superseded by another document must not
// jump the next ordinary open of 42 to page 7.
describe("document workspace pending jump", () => {
  it("drops a jump for another document when one is selected", () => {
    store.setState({ openDocuments: [doc(50)] })
    store.getState().setPendingJump({ documentId: 42, page: 7 })
    store.getState().setActiveDocument(50)
    expect(store.getState().pendingJump).toBeNull()
  })

  it("drops a jump for another document when one is opened", () => {
    store.getState().setPendingJump({ documentId: 42, page: 7 })
    store.getState().openDocument(doc(50))
    expect(store.getState().pendingJump).toBeNull()
  })

  it("keeps the jump for the document being opened", () => {
    store.setState({ openDocuments: [doc(42)] })
    store.getState().setPendingJump({ documentId: 42, page: 7 })
    store.getState().setActiveDocument(42)
    store.getState().openDocument(doc(42))
    expect(store.getState().pendingJump).toEqual({ documentId: 42, page: 7 })
  })
})
