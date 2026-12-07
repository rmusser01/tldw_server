import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { CronDisplay, cronToHuman } from "../CronDisplay"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: unknown) =>
      typeof defaultValue === "string" ? defaultValue : _key
  })
}))

describe("CronDisplay & cronToHuman", () => {
  it("formats weekday ranges like MON-FRI without malformed pluralization", () => {
    expect(cronToHuman("0 8 * * MON-FRI")).toBe("Weekdays at 08:00")
    expect(cronToHuman("0 8 * * 1-5")).toBe("Weekdays at 08:00")
    expect(cronToHuman("0 8 * * MON-FRI")).not.toContain("MON-FRIs")
  })

  it("formats non-zero minute offsets on hourly interval schedules", () => {
    expect(cronToHuman("30 */6 * * *")).toBe("Every 6 hours at :30")
    expect(cronToHuman("0 */6 * * *")).toBe("Every 6 hours")
    expect(cronToHuman("15 * * * *")).toBe("Every hour at :15")
  })

  it("formats single weekday and weekend schedules cleanly", () => {
    expect(cronToHuman("0 9 * * MON")).toBe("Mondays at 09:00")
    expect(cronToHuman("0 10 * * SAT,SUN")).toBe("Weekends at 10:00")
  })

  it("renders human-readable schedule or No schedule fallback", () => {
    const { rerender } = render(<CronDisplay expression="0 8 * * MON-FRI" />)
    expect(screen.getByText("Weekdays at 08:00")).toBeInTheDocument()

    rerender(<CronDisplay expression={null} />)
    expect(screen.getByText("No schedule")).toBeInTheDocument()
  })
})
