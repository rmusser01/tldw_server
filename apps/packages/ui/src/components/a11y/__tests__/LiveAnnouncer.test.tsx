import { StrictMode } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { LiveAnnouncer, LiveRegion, useAnnounce, useLiveAnnouncement } from "../LiveAnnouncer"

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => { vi.useRealTimers() })

function Feedback() {
  const announce = useAnnounce()
  return (
    <button onClick={() => {
      announce("Note saved")
      announce("Chat unavailable", "assertive")
    }}>Publish</button>
  )
}

it("expires each batch without remounting later entries or resetting their deadlines", () => {
  const { unmount } = render(<StrictMode><LiveAnnouncer><Feedback /></LiveAnnouncer></StrictMode>)
  const regions = ["polite", "assertive"].map(priority => screen.getByTestId("live-announcer-" + priority))
  const button = screen.getByRole("button")
  fireEvent.click(button)
  act(() => vi.advanceTimersByTime(3000))
  fireEvent.click(button)
  const latest = regions.map(region => {
    expect(region.childElementCount).toBe(2)
    return region.lastElementChild
  })
  act(() => vi.advanceTimersByTime(1000))
  regions.forEach((region, i) => {
    expect(region.childElementCount).toBe(1)
    expect(region.firstElementChild).toBe(latest[i])
  })
  act(() => vi.advanceTimersByTime(3000))
  regions.forEach(region => expect(region.childElementCount).toBe(0))
  fireEvent.click(button)
  unmount()
  expect(vi.getTimerCount()).toBe(0)
})

function ShareFeedback() {
  const [entries, publish, clear] = useLiveAnnouncement()
  return (
    <>
      <button onClick={() => { clear(); publish("Link copied") }}>Copy</button>
      <LiveRegion announcements={entries} />
    </>
  )
}

it("adds a fresh node when identical feedback replaces a cleared message in one update", () => {
  render(<ShareFeedback />)
  const button = screen.getByRole("button")
  fireEvent.click(button)
  const first = screen.getByText("Link copied")
  act(() => vi.advanceTimersByTime(2000))
  fireEvent.click(button)
  expect(screen.getByText("Link copied")).not.toBe(first)
  act(() => vi.advanceTimersByTime(2000))
  expect(screen.getByText("Link copied")).toBeTruthy()
  act(() => vi.advanceTimersByTime(2000))
  expect(screen.queryByText("Link copied")).toBeNull()
})
