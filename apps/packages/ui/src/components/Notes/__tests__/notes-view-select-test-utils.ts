import { fireEvent, screen, waitFor } from '@testing-library/react'

/**
 * Opens the Notes "View" select (NL-12), so a test can pick a view by its
 * option's test id, `notes-view-mode-<view>`.
 */
export const openNotesViewSelect = async (): Promise<void> => {
  const select = await screen.findByTestId('notes-view-select')
  fireEvent.mouseDown(select.querySelector('.ant-select-content') || select)
  await waitFor(() => {
    if (!document.querySelector('[data-testid="notes-view-mode-list"]')) {
      throw new Error('the View select did not open')
    }
  })
}
