import React from 'react'
import { describe, expect, it, vi, afterEach } from 'vitest'
import { act, render, renderHook, screen } from '@testing-library/react'
import { useDebounce } from '../useDebounce'

function DebounceProbe({ value, delay }: { value: string; delay: number }) {
  const debounced = useDebounce(value, delay)
  return <div data-testid="debounced-value">{debounced}</div>
}

describe('useDebounce', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('delays value updates until the debounce duration elapses', () => {
    vi.useFakeTimers()

    const { rerender } = render(<DebounceProbe value="" delay={300} />)
    expect(screen.getByTestId('debounced-value')).toHaveTextContent('')

    act(() => {
      rerender(<DebounceProbe value="abc" delay={300} />)
    })
    expect(screen.getByTestId('debounced-value')).toHaveTextContent('')

    act(() => {
      vi.advanceTimersByTime(299)
    })
    expect(screen.getByTestId('debounced-value')).toHaveTextContent('')

    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(screen.getByTestId('debounced-value')).toHaveTextContent('abc')
  })

  it('coalesces rapid input changes to the latest value', () => {
    vi.useFakeTimers()

    const { rerender } = render(<DebounceProbe value="a" delay={300} />)
    act(() => {
      rerender(<DebounceProbe value="ab" delay={300} />)
      rerender(<DebounceProbe value="abc" delay={300} />)
    })

    act(() => {
      vi.advanceTimersByTime(300)
    })
    expect(screen.getByTestId('debounced-value')).toHaveTextContent('abc')
  })

  it('reschedules a changed delay and preserves object identity', () => {
    vi.useFakeTimers()
    const first = { id: 1 }
    const second = { id: 2 }
    const hook = renderHook(({ value, delay }) => useDebounce(value, delay), {
      initialProps: { value: first, delay: 300 },
    })
    expect(hook.result.current).toBe(first)
    hook.rerender({ value: second, delay: 300 })
    act(() => vi.advanceTimersByTime(150))
    hook.rerender({ value: second, delay: 200 })
    act(() => vi.advanceTimersByTime(199))
    expect(hook.result.current).toBe(first)
    act(() => vi.advanceTimersByTime(1))
    expect(hook.result.current).toBe(second)
    hook.rerender({ value: first, delay: 300 })
    hook.unmount()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('retains callable values without invoking them', () => {
    vi.useFakeTimers()
    const first = vi.fn(() => 'first')
    const second = vi.fn(() => 'second')
    const hook = renderHook(({ value }) => useDebounce(value, 100), { initialProps: { value: first } })
    expect(hook.result.current).toBe(first)
    hook.rerender({ value: second })
    act(() => vi.advanceTimersByTime(100))
    expect(hook.result.current).toBe(second)
    expect(first).not.toHaveBeenCalled()
    expect(second).not.toHaveBeenCalled()
  })
})
