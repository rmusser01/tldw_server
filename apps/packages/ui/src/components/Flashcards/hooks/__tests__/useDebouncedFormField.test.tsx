import React from "react"
import { Form, Input } from "antd"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it } from "vitest"
import { useDebouncedFormField } from "../useDebouncedFormField"

function Preview() {
  const [form] = Form.useForm<{ front?: string }>()
  const value = useDebouncedFormField(form, "front", 25)
  return (
    <Form form={form}>
      <Form.Item name="front"><Input aria-label="Front" /></Form.Item>
      <output aria-label="Preview">{value}</output>
      <button type="button" onClick={() => form.resetFields()}>Reset</button>
    </Form>
  )
}

it("watches the form field, delays the preview, and restores empty text on reset", async () => {
  render(<Preview />)
  const preview = screen.getByLabelText("Preview")
  expect(preview).toBeEmptyDOMElement()
  fireEvent.change(screen.getByRole("textbox", { name: "Front" }), { target: { value: "answer" } })
  expect(preview).toBeEmptyDOMElement()
  await waitFor(() => expect(preview).toHaveTextContent("answer"))
  fireEvent.click(screen.getByRole("button", { name: "Reset" }))
  await waitFor(() => expect(preview).toBeEmptyDOMElement())
})
