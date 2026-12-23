// @vitest-environment jsdom
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { mountReady } from "./form.test-harness";

describe("Sidepanel delivery options", () => {
  it("exposes the existing settings as checkable menu items without sending the draft", async () => {
    const user = userEvent.setup();
    const fixture = await mountReady({ mode: "pro" });
    try {
      const draft = screen.getByTestId("chat-input");
      fireEvent.change(draft, { target: { value: "An unsent draft" } });

      const name = "Open message delivery options";
      const trigger = screen.getByRole("button", { name });
      trigger.focus();
      await user.keyboard("{Enter}");

      const menu = await screen.findByRole("menu", { name });
      const settings = within(menu).getAllByRole("menuitemcheckbox");
      expect(settings).toHaveLength(3);
      expect(trigger).toHaveAttribute("aria-controls", menu.id);
      await waitFor(() => expect(settings[0]).toHaveFocus());

      const ocr = within(menu).getByRole("menuitemcheckbox", { name: "useOCR" });
      const wasChecked = ocr.getAttribute("aria-checked") === "true";
      await user.click(ocr);
      expect(trigger).toHaveAttribute("aria-expanded", "false");
      expect(trigger).toHaveFocus();
      expect(draft).toHaveValue("An unsent draft");
      expect(fixture.provider).not.toHaveBeenCalled();

      await user.keyboard("{Enter}");
      expect(trigger).toHaveAttribute("aria-expanded", "true");
      const reopened = await screen.findByRole("menu", { name });
      expect(within(reopened).getByRole("menuitemcheckbox", {
        name: "useOCR",
        checked: !wasChecked,
      })).toBeInTheDocument();
    } finally {
      await fixture.cleanup();
    }
  });
});
