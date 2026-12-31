import { ConfigProvider } from "antd"
import type { ReactNode } from "react"
import { render as renderWithQuery } from "./render-with-watchlists-query"

// Keep real AntD controls and accessible names. These interaction suites
// don't need jsdom to recalculate injected styles or animate each update.
export const render = (ui: ReactNode) =>
  renderWithQuery(ui, {
    wrapper: ({ children }) => (
      <ConfigProvider theme={{ zeroRuntime: true, token: { motion: false } }}>
        {children}
      </ConfigProvider>
    )
  })
