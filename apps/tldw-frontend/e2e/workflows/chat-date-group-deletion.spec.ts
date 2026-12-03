import { expect, test } from "@playwright/test"
import { injectHistoryStorage } from "../../../extension/tests/e2e/utils/history-storage"
import type * as HistoryStorage from "../../../extension/tests/e2e/utils/history-storage-entry"

for (const scenario of ["pending settings", "attachment failure", "success"] as const) {
  test(`local date-group deletion in IndexedDB: ${scenario}`, async ({ page }) => {
    // A fresh origin exercises the retired helper without enabling its UI or touching user data.
    await page.route("http://localhost/date-group-fixture", route =>
      route.fulfill({ contentType: "text/html", body: "<title>Local history fixture</title>" }))
    await page.goto("http://localhost/date-group-fixture")
    await injectHistoryStorage(page)
    const result = await page.evaluate(async scenario => {
      const storage = (window as Window & { __h1Storage?: typeof HistoryStorage }).__h1Storage
      if (!storage) throw new Error("The history storage fixture did not load")
      const { db, deleteHistoriesByDateRange } = storage
      const ids = ["first", "second", "pinned", "yesterday", "lastWeek", "older"]
      const day = (daysAgo: number) => {
        const date = new Date()
        date.setDate(date.getDate() - daysAgo)
        return date.setHours(12, 0, 0, 0)
      }
      const times = [day(0) + 1, day(0), day(0), day(1), day(7), day(8)]
      for (const [index, id] of ids.entries()) {
        const createdAt = times[index]
        await db.chatHistories.add({ id, createdAt, title: id, is_rag: false, is_pinned: id === "pinned" })
        await db.messages.add({ id, history_id: id, createdAt, name: "User", content: id, role: "user" })
        await db.searchTokens.add({ token: id, history_id: id })
        await db.compareStates.add({
          history_id: id, compareMode: false, compareSelectedModels: [], compareSelectionByCluster: {},
          compareCanonicalByCluster: {}, compareContinuationModeByCluster: {}, compareSplitChats: {},
          compareActiveModelsByCluster: {}, updatedAt: createdAt
        })
        await db.sessionFiles.add({
          sessionId: id, createdAt, retrievalEnabled: true,
          files: [{ id, filename: id, content: id, type: "text/plain", size: id.length, uploadedAt: createdAt, processed: true }]
        })
      }
      if (scenario === "pending settings") {
        await db.chatHistories.update("second", {
          local_settings_guard: { initialized: true, revision: "test", pending: ["in flight"] }
        })
      } else if (scenario === "attachment failure") {
        db.sessionFiles.hook("deleting", id => {
          if (id === "second") throw new Error("Attachment deletion failed")
        })
      }
      const snapshot = () => Promise.all(ids.map(async id => ({
        id, rows: await Promise.all([
          db.chatHistories.get(id), db.messages.get(id), db.searchTokens.get([id, id]),
          db.compareStates.get(id), db.sessionFiles.get(id)
        ])
      })))
      const before = await snapshot()
      let error = ""
      let deleted: string[] = []
      try {
        deleted = await deleteHistoriesByDateRange("today")
      } catch (cause) {
        error = String(cause)
      }
      const after = await snapshot()
      const otherGroups: string[][] = []
      if (scenario === "success") {
        for (const label of ["unknown", "pinned", "yesterday", "last7Days", "older"]) {
          otherGroups.push(await deleteHistoriesByDateRange(label))
        }
      }
      return { before, after, deleted, otherGroups, error }
    }, scenario)
    if (scenario === "success") {
      expect(result.error).toBe("")
      expect(result.deleted).toEqual(["first", "second"])
      expect(result.after.slice(0, 2).every(item => item.rows.every(row => row === undefined))).toBe(true)
      expect(result.after.slice(2)).toEqual(result.before.slice(2))
      expect(result.otherGroups).toEqual([[], ["pinned"], ["yesterday"], ["lastWeek"], ["older"]])
    } else {
      expect(result.error).toContain(scenario === "pending settings" ? "history_settings_write_pending" : "Attachment deletion failed")
      expect(result.after).toEqual(result.before)
    }
  })
}
