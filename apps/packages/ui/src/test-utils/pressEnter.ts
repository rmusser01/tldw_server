import { fireEvent } from "@testing-library/react"

/** Presses Enter as browsers do: user-event leaves keyCode at 0, which Ant Design's Select ignores. */
export const pressEnter = (input: Element) => {
  const init = { key: "Enter", code: "Enter", keyCode: 13 }
  fireEvent.keyDown(input, init)
  fireEvent.keyUp(input, init)
}
