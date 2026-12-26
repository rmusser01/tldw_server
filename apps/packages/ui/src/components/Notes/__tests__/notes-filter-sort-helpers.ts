import { fireEvent, screen } from '@testing-library/react'

/** Opens a section toggle the way a reader would, unless it is already open. */
const openByToggle = async (testId: string) => {
  const toggle = await screen.findByTestId(testId)
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle)
}

/** Opens the sidebar's Filter & sort panel (closed by default). */
export const openFilterSortPanel = () => openByToggle('notes-filter-sort-toggle')

/** Opens the sidebar's Recent notes section (collapsed by default). */
export const openRecentSection = () => openByToggle('notes-section-recent-toggle')
