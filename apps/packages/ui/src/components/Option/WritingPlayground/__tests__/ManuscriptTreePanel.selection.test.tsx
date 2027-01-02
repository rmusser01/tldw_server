import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useWritingPlaygroundStore } from "@/store/writing-playground"
import { ManuscriptTreePanel } from "../ManuscriptTreePanel"

const renderPanel = (props: Partial<React.ComponentProps<typeof ManuscriptTreePanel>> = {}) => {
  const client = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity, retry: false } }
  })
  client.setQueryData(["manuscript-projects"], {
    projects: [{ id: "project-1", title: "Novel", word_count: 4 }]
  })
  client.setQueryData(["manuscript-structure", "project-1"], {
    parts: [],
    unassigned_chapters: [
      {
        id: "chapter-1",
        title: "Chapter 1",
        word_count: 4,
        version: 1,
        scenes: [{ id: "scene-1", title: "Scene A", word_count: 2, version: 3 }]
      }
    ]
  })
  return render(
    <QueryClientProvider client={client}>
      <ManuscriptTreePanel isOnline={false} {...props} />
    </QueryClientProvider>
  )
}

const activeNodeId = () => useWritingPlaygroundStore.getState().activeNodeId

describe("ManuscriptTreePanel selection", () => {
  afterEach(() => {
    cleanup()
    useWritingPlaygroundStore.setState({
      activeProjectId: null,
      activeNodeId: null,
      activeNodeType: null
    })
  })

  it("opens a project and goes back with real buttons", async () => {
    renderPanel()
    fireEvent.click(screen.getByRole("button", { name: /Novel/ }))
    fireEvent.click(await screen.findByRole("button", { name: /All Projects/ }))
    expect(await screen.findByRole("button", { name: /Novel/ })).toBeInTheDocument()
  })

  it("keeps the active scene when it is picked again from the drawer", async () => {
    useWritingPlaygroundStore.setState({
      activeProjectId: "project-1",
      activeNodeId: "scene-1",
      activeNodeType: "scene"
    })
    const onSceneSelected = vi.fn()
    renderPanel({ onSceneSelected })

    fireEvent.click(screen.getByText("Scene A (2w)"))
    await waitFor(() => expect(onSceneSelected).toHaveBeenCalledTimes(1))
    expect(activeNodeId()).toBe("scene-1")
  })

  it("still deselects the active scene in the pinned sidebar", async () => {
    useWritingPlaygroundStore.setState({
      activeProjectId: "project-1",
      activeNodeId: "scene-1",
      activeNodeType: "scene"
    })
    renderPanel()

    fireEvent.click(screen.getByText("Scene A (2w)"))
    await waitFor(() => expect(activeNodeId()).toBeNull())
  })
})
