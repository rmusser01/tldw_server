import { renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { useConfirmDanger } from "../confirm-danger"

const confirm = vi.hoisted(() => vi.fn())
vi.mock("@/hooks/useAntdModal", () => ({ useAntdModal: () => ({ confirm }) }))

describe("confirmation timing", () => {
  it("keeps immediate confirmation as the default", async () => {
    const { result } = renderHook(useConfirmDanger)
    const decision = result.current({ content: "Proceed?" })
    confirm.mock.lastCall![0].onOk()
    await expect(decision).resolves.toBe(true)
  })

  it("can wait until focus returns to the trigger before removing it", async () => {
    const { result } = renderHook(useConfirmDanger)
    const decision = result.current({ content: "Remove?", waitForClose: true })
    const dialog = confirm.mock.lastCall![0]
    const settled = vi.fn()
    void decision.then(settled)
    dialog.onOk()
    await Promise.resolve()
    expect(settled).not.toHaveBeenCalled()
    dialog.afterClose()
    await expect(decision).resolves.toBe(true)
  })

  it("does not treat dismissal as confirmation", async () => {
    const { result } = renderHook(useConfirmDanger)
    const decision = result.current({ content: "Remove?", waitForClose: true })
    const dialog = confirm.mock.lastCall![0]
    dialog.onCancel()
    dialog.afterClose()
    await expect(decision).resolves.toBe(false)
  })
})
