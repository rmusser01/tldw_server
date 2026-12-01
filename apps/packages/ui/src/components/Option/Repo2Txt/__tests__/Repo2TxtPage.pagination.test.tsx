import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createInstance } from "i18next"
import { initReactI18next } from "react-i18next"
import { beforeAll, describe, expect, it } from "vitest"
import optionEn from "@/assets/locale/en/option.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import Repo2TxtRoute from "@/routes/option-repo2txt"

beforeAll(async () => {
  await createInstance()
    .use(ICUWithInterpolation)
    .use(initReactI18next)
    .init({
      lng: "en",
      resources: { en: { option: optionEn } },
      react: { useSuspense: false }
    })
})

const button = (name: string) => screen.getByRole("button", { name })
const checkbox = (file: string) =>
  screen.getByRole("checkbox", { name: `Select ${file}` })
const fileName = (index: number, extension = "txt") =>
  `note-${String(index).padStart(4, "0")}.${extension}`

async function loadDirectory(paths: string[]) {
  const files = paths.map((path) => new File([`Contents of ${path}`], path))
  fireEvent.change(screen.getByTestId("repo2txt-local-directory-input"), {
    target: { files }
  })
  await screen.findByRole("checkbox", { name: `Select ${paths[0]}` })
}

describe("Repo2Txt file selection pages", () => {
  it("bounds mounted rows for 5,000 files and keeps whole-source defaults on the last page", async () => {
    const user = userEvent.setup()
    const { container } = render(<Repo2TxtRoute />)
    await user.click(button("Local"))
    await loadDirectory(
      Array.from({ length: 5000 }, (_, index) => fileName(index, "md"))
    )

    expect(container.querySelectorAll("li input[type=checkbox]")).toHaveLength(
      50
    )
    expect(screen.getByText("5000/5000 selected")).toBeVisible()
    expect(checkbox(fileName(0, "md"))).toBeChecked()
    await user.click(button("Go to page 100"))
    expect(checkbox(fileName(4999, "md"))).toBeChecked()
    expect(container.querySelectorAll("li input[type=checkbox]")).toHaveLength(
      50
    )
    expect(
      screen.queryByRole("checkbox", { name: `Select ${fileName(0, "md")}` })
    ).toBeNull()
    await user.click(button("Go to page 1"))
    expect(checkbox(fileName(0, "md"))).toBeChecked()
  })

  it("uses the keyboard to select a later file and exports checked paths hidden by the filter", async () => {
    const user = userEvent.setup()
    render(<Repo2TxtRoute />)
    await user.click(button("Local"))
    const paths = Array.from({ length: 103 }, (_, index) => fileName(index))
    paths[102] = "default.md"
    await loadDirectory(paths)
    await user.click(checkbox(fileName(0)))

    const filter = screen.getByRole("searchbox")
    filter.focus()
    const next = button("Next page")
    for (let step = 0; step < 10 && document.activeElement !== next; step++) {
      await user.tab()
    }
    expect(next).toHaveFocus()
    await user.keyboard("{Enter}")
    await user.tab()
    expect(checkbox(fileName(50))).toHaveFocus()
    await user.keyboard("[Space]")
    expect(checkbox(fileName(50))).toBeChecked()

    await user.type(filter, "default")
    expect(screen.getAllByRole("checkbox")).toHaveLength(1)
    expect(checkbox("default.md")).toBeChecked()
    expect(screen.getByText("3/103 selected")).toBeVisible()
    await user.click(button("Generate Output"))
    const output = screen.getByRole<HTMLTextAreaElement>("textbox", {
      name: "Repo2txt output preview"
    })
    await waitFor(() =>
      expect(output.value).toContain("Contents of default.md")
    )
    expect(output.value).toContain(`Contents of ${fileName(0)}`)
    expect(output.value).toContain(`Contents of ${fileName(50)}`)
    expect(output.value).not.toContain(`Contents of ${fileName(51)}`)

    await user.clear(filter)
    expect(checkbox(fileName(0))).toBeChecked()
    await user.click(button("Next page"))
    expect(checkbox(fileName(50))).toBeChecked()
    await user.click(filter)
    await user.tab()
    expect(button("Previous page")).toHaveFocus()
    await user.keyboard("{Enter}")
    await user.tab()
    expect(checkbox(fileName(0))).toHaveFocus()
  })

  it("returns to the first page when a filter or replacement source changes the results", async () => {
    const user = userEvent.setup()
    render(<Repo2TxtRoute />)
    await user.click(button("Local"))
    const paths = Array.from({ length: 101 }, (_, index) => fileName(index))
    await loadDirectory(paths)
    await user.click(button("Next page"))
    const filter = screen.getByRole("searchbox")
    await user.type(filter, "note-00")
    expect(checkbox(fileName(0))).toBeVisible()
    await user.type(filter, "-absent")
    expect(screen.queryAllByRole("checkbox")).toHaveLength(0)
    await user.clear(filter)
    expect(checkbox(fileName(0))).toBeVisible()
    await user.click(button("Next page"))
    await loadDirectory(paths.map((path) => `other-${path}`))
    expect(checkbox(`other-${fileName(0)}`)).not.toBeChecked()
    expect(screen.getByText("0/101 selected")).toBeVisible()
  })
})
