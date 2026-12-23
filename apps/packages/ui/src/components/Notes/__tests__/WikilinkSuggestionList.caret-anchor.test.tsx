import React from 'react'
import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { WikilinkSuggestionList } from '../WikilinkSuggestionList'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (_key: string, options?: { defaultValue?: string; count?: number }) =>
      String(options?.defaultValue ?? _key).replace('{{count}}', String(options?.count ?? ''))
  })
}))

const rect = (top: number, height: number) =>
  ({ top, bottom: top + height, left: 0, right: 400, width: 400, height, x: 0, y: top, toJSON: () => ({}) }) as DOMRect

// jsdom has no layout: the wrapper spans y=100..700, and the textarea's top is where the caret line sits.
const renderAt = (textareaTop: number) => {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    if (this.dataset.testid === 'wrap') return rect(100, 600)
    if (this.tagName === 'TEXTAREA') return rect(textareaTop, 300)
    return rect(0, 0)
  })
  render(
    <div data-testid="wrap" className="relative">
      <textarea defaultValue="Plan: [[pla" style={{ lineHeight: '20px' }} />
      <WikilinkSuggestionList
        open
        listboxId="wikilink-list"
        suggestions={[{ id: '1', title: 'Plan' }]}
        displayCounts={new Map()}
        selectionIndex={0}
        onApply={() => {}}
        activeQuery="pla"
      />
    </div>
  )
  return screen.getByTestId('notes-wikilink-suggestions').parentElement as HTMLElement
}

describe('WikilinkSuggestionList caret anchoring (R2-LNK-03)', () => {
  afterEach(() => vi.restoreAllMocks())

  it('opens just under the caret line, not at the editor bottom', () => {
    const list = renderAt(300)
    // caret line 300..320 in a wrapper starting at 100: 320 - 100 + 4
    expect(list.style.top).toBe('224px')
    expect(list).not.toHaveClass('bottom-2')
  })

  it('opens above the caret line when there is no room below it', () => {
    const list = renderAt(650)
    // caret line 650..670 in a wrapper ending at 700: 700 - 650 + 4
    expect(list.style.bottom).toBe('54px')
    expect(list.style.top).toBe('')
  })
})
