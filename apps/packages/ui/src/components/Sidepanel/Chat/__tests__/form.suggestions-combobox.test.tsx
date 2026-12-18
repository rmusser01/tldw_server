// @vitest-environment jsdom
/**
 * AX-12: the side panel's slash menu was option buttons with no listbox and
 * no ids, and the textarea did not point into it, so a screen reader stayed
 * silent while the user arrowed through commands.
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { mountReady } from "./form.test-harness";

describe("Sidepanel composer suggestions (AX-12)", () => {
  it("points the textarea into the slash command listbox", async () => {
    const fixture = await mountReady();
    try {
      const textarea = screen.getByTestId("chat-input");
      // A textarea keeps its textbox role; it points into the menu instead.
      expect(textarea).not.toHaveAttribute("role");
      expect(textarea).not.toHaveAttribute("aria-expanded");
      expect(textarea).toHaveAttribute("aria-autocomplete", "list");
      expect(textarea).not.toHaveAttribute("aria-controls");

      fireEvent.change(textarea, { target: { value: "/" } });
      const listbox = await screen.findByRole("listbox", { name: "Commands" });
      expect(textarea).not.toHaveAttribute("aria-expanded");
      expect(textarea).toHaveAttribute("aria-controls", listbox.id);
      const options = within(listbox).getAllByRole("option");
      expect(options.length).toBeGreaterThan(1);
      expect(textarea).toHaveAttribute("aria-activedescendant", options[0].id);

      fireEvent.keyDown(textarea, { key: "ArrowDown" });
      await waitFor(() =>
        expect(textarea).toHaveAttribute("aria-activedescendant", options[1].id),
      );
      expect(options[1]).toHaveAttribute("aria-selected", "true");
      fireEvent.blur(textarea, { relatedTarget: document.body });
      expect(textarea).toHaveValue("/");
      expect(textarea).not.toHaveAttribute("aria-controls");
      expect(textarea).not.toHaveAttribute("aria-activedescendant");
      expect(listbox).not.toBeInTheDocument();
    } finally {
      await fixture.cleanup();
    }
  });
});

it("keeps slash navigation out of composition and modified keystrokes", async () => {
  const fixture = await mountReady();
  try {
    const input = screen.getByTestId("chat-input");
    input.focus();
    fireEvent.change(input, { target: { value: "/" } });
    const list = await screen.findByRole("listbox", { name: "Commands" });
    const options = within(list).getAllByRole("option");
    fireEvent.compositionStart(input);
    expect(fireEvent.keyDown(input, { key: "ArrowDown" })).toBe(true);
    expect(fireEvent.keyDown(input, { key: "Enter" })).toBe(true);
    fireEvent.compositionEnd(input);
    for (const key of [
      { key: "Enter", isComposing: true },
      { key: "Escape", keyCode: 229 },
      { key: "ArrowUp", altKey: true },
      { key: "ArrowDown", shiftKey: true },
      { key: "Enter", shiftKey: true },
      { key: "Tab", shiftKey: true },
    ]) {
      expect(fireEvent.keyDown(input, key)).toBe(true);
      expect(input).toHaveValue("/");
      expect(input).toHaveAttribute("aria-activedescendant", options[0].id);
    }
    fireEvent.keyDown(input, { key: "ArrowUp" });
    expect(input).toHaveAttribute("aria-activedescendant", options[options.length - 1].id);
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input).toHaveAttribute("aria-activedescendant", options[0].id);
    expect(fireEvent.keyDown(input, { key: "Escape" })).toBe(false);
    expect(input).toHaveValue("/");
    expect(input).not.toHaveAttribute("aria-activedescendant");
    expect(input).not.toHaveAttribute("aria-controls");
    expect(input).toHaveFocus();
    fireEvent.change(input, { target: { value: "" } });
    fireEvent.change(input, { target: { value: "/" } });
    const reopened = await screen.findByRole("listbox", { name: "Commands" });
    expect(input).toHaveAttribute("aria-controls", reopened.id);
    expect(input).toHaveAttribute("aria-activedescendant", within(reopened).getAllByRole("option")[0].id);
  } finally {
    await fixture.cleanup();
  }
});
