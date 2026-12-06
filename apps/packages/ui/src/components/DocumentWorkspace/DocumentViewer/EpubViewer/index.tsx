import React, { useEffect, useRef, useCallback, useState } from "react"
import { useTranslation } from "react-i18next"
import { Spin } from "antd"
import type { Book, Rendition, NavItem } from "epubjs"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { TextSelectionPopover } from "../TextSelectionPopover"
import { EpubSearch } from "./EpubSearch"
import { EPUB_THEMES, FONT_FAMILY_CSS } from "@/hooks/document-workspace/useEpubSettings"
import type { EpubLocation } from "@/hooks/document-workspace/useEpubReader"
import type { TocItem, Annotation, AnnotationColor, EpubTheme, EpubScrollMode, EpubSpreadMode, EpubFontFamily } from "../../types"
import { isEditableTarget } from "@/utils/editable-target"

// Color mapping for EPUB highlights
const HIGHLIGHT_COLORS: Record<AnnotationColor, string> = {
  yellow: "rgba(254, 240, 138, 0.4)",
  green: "rgba(187, 247, 208, 0.4)",
  blue: "rgba(191, 219, 254, 0.4)",
  pink: "rgba(251, 207, 232, 0.4)"
}

type RelocatedLocation = {
  start?: {
    cfi?: string
  }
}

type RelocatedSetters = {
  setCurrentCfi: (cfi: string) => void
  setCurrentPercentage: (percentage: number) => void
  setCurrentPage: (page: number) => void
}

const applyRelocatedLocation = (
  book: Book,
  location: RelocatedLocation | null | undefined,
  setters: RelocatedSetters
): { cfi: string; percentage: number; locationIndex: number } | null => {
  const cfi = location?.start?.cfi
  if (!cfi) return null

  const percentage = book.locations.percentageFromCfi(cfi) || 0
  const locationIndex = Number(book.locations.locationFromCfi(cfi) ?? 0)

  setters.setCurrentCfi(cfi)
  setters.setCurrentPercentage(percentage * 100)
  setters.setCurrentPage(locationIndex + 1) // 1-indexed for UI consistency

  return { cfi, percentage, locationIndex }
}

/**
 * Convert epub.js NavItem to our TocItem format
 */
function convertNavToTocItems(nav: NavItem[], level: number = 0): TocItem[] {
  return nav.map((item, idx) => ({
    title: item.label.trim(),
    page: idx + 1,
    level,
    href: item.href,
    children: item.subitems ? convertNavToTocItems(item.subitems, level + 1) : undefined
  }))
}

/**
 * Build theme body overrides from typography settings
 */
const buildTypographyOverrides = (
  fontFamily: EpubFontFamily,
  fontSize: number,
  lineHeight: number
): Record<string, string> => ({
  "font-family": FONT_FAMILY_CSS[fontFamily],
  "font-size": fontSize === 100 ? "1em" : `${fontSize}%`,
  "line-height": String(lineHeight),
  "padding": "20px"
})

interface EpubViewerProps {
  url: string
  documentId: number
  onLoadSuccess?: (data: { chapterCount: number; toc: NavItem[] }) => void
  onLoadError?: (error: Error) => void
  onLocationChange?: (location: EpubLocation) => void
}

/**
 * EPUB viewer component using epub.js.
 *
 * Renders EPUB documents with chapter navigation, text selection,
 * and progress tracking via CFI (Canonical Fragment Identifier).
 */
export const EpubViewer: React.FC<EpubViewerProps> = ({
  url,
  documentId,
  onLoadSuccess,
  onLoadError,
  onLocationChange
}) => {
  const { t } = useTranslation(["option", "common"])
  const containerRef = useRef<HTMLDivElement>(null)
  const bookRef = useRef<Book | null>(null)
  const renditionRef = useRef<Rendition | null>(null)

  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [toc, setToc] = useState<NavItem[]>([])
  const [renditionGeneration, setRenditionGeneration] = useState(0)
  const tocRef = useRef<NavItem[]>([])
  const relocatedPageRef = useRef<number | null>(null)
  const locationsReadyRef = useRef(false)
  const mountedRef = useRef(true)
  const onLocationChangeRef = useRef(onLocationChange)
  onLocationChangeRef.current = onLocationChange
  const renditionCleanupRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  // Text selection state for popover
  const [selection, setSelection] = useState<{
    text: string
    cfi: string
    rect: DOMRect
  } | null>(null)
  const clearSelection = useCallback(() => {
    setSelection(null)
    for (const frame of containerRef.current?.querySelectorAll("iframe") ?? []) {
      frame.contentDocument?.getSelection()?.removeAllRanges()
    }
  }, [])
  const dismissSelectionOnEscape = useCallback((event: KeyboardEvent) => {
    if (event.key === "Escape") clearSelection()
  }, [clearSelection])
  const captureSelection = useCallback((rendition: Rendition, cfi: string) => {
    if (renditionRef.current !== rendition) return
    const range = rendition.getRange(cfi)
    const text = range?.toString().trim()
    if (!range || !text) return
    const rect = range.getBoundingClientRect()
    const frame = range.startContainer.ownerDocument?.defaultView?.frameElement
    const frameRect = frame?.getBoundingClientRect()
    setSelection({
      text,
      cfi,
      rect: new DOMRect(
        rect.left + (frameRect?.left ?? 0),
        rect.top + (frameRect?.top ?? 0),
        rect.width,
        rect.height
      )
    })
  }, [])

  // Store access
  const currentPage = useDocumentWorkspaceStore((s) => s.currentPage)
  const setCurrentPage = useDocumentWorkspaceStore((s) => s.setCurrentPage)
  const setTotalPages = useDocumentWorkspaceStore((s) => s.setTotalPages)
  const currentCfi = useDocumentWorkspaceStore((s) => s.currentCfi)
  const setCurrentCfi = useDocumentWorkspaceStore((s) => s.setCurrentCfi)
  const setCurrentPercentage = useDocumentWorkspaceStore((s) => s.setCurrentPercentage)
  const setCurrentChapterTitle = useDocumentWorkspaceStore((s) => s.setCurrentChapterTitle)
  const setCurrentChapterHref = useDocumentWorkspaceStore((s) => s.setCurrentChapterHref)
  const setEpubTocForDocument = useDocumentWorkspaceStore((s) => s.setEpubTocForDocument)
  const annotations = useDocumentWorkspaceStore((s) => s.annotations)
  const epubTheme = useDocumentWorkspaceStore((s) => s.epubTheme)
  const epubScrollMode = useDocumentWorkspaceStore((s) => s.epubScrollMode)
  const epubSpreadMode = useDocumentWorkspaceStore((s) => s.epubSpreadMode)
  const epubFontSize = useDocumentWorkspaceStore((s) => s.epubFontSize)
  const epubFontFamily = useDocumentWorkspaceStore((s) => s.epubFontFamily)
  const epubLineHeight = useDocumentWorkspaceStore((s) => s.epubLineHeight)

  // Shared listener attachment used by both initial rendition creation and layout recreation
  const attachRenditionListeners = useCallback(
    (
      rendition: Rendition,
      book: Book,
      tocItems: NavItem[]
    ): (() => void) => {
      const isCurrent = () => mountedRef.current && renditionRef.current === rendition

      const findTocItem = (items: NavItem[], href?: string): NavItem | undefined => {
        if (!href) return undefined
        const normalizedHref = href.split("#")[0]
        for (const item of items) {
          if (item.href && normalizedHref.includes(item.href.split("#")[0])) {
            return item
          }
          if (item.subitems) {
            const found = findTocItem(item.subitems, href)
            if (found) return found
          }
        }
        return undefined
      }

      const handleRelocated = (location: any) => {
        if (!isCurrent()) return

        const store = useDocumentWorkspaceStore.getState()
        const relocated = applyRelocatedLocation(book, location, {
          setCurrentCfi: store.setCurrentCfi,
          setCurrentPercentage: store.setCurrentPercentage,
          setCurrentPage: (page) => {
            relocatedPageRef.current = page
            store.setCurrentPage(page)
          }
        })
        if (!relocated) return
        const { cfi, percentage } = relocated

        let chapterTitle: string | undefined
        let chapterIndex: number | undefined

        const spine = book.spine as any
        const href: string | undefined = location?.start?.href
        const chapter = href ? spine?.get?.(href) : null
        if (chapter) {
          chapterIndex = chapter.index
        }

        const tocItem = findTocItem(tocItems, href)
        if (tocItem) {
          chapterTitle = tocItem.label.trim()
        }

        store.setCurrentChapterTitle(chapterTitle ?? null)
        store.setCurrentChapterHref(href ?? null)

        onLocationChangeRef.current?.({
          cfi,
          percentage: percentage * 100,
          chapterIndex,
          chapterTitle
        })
      }

      const handleSelected = (cfiRange: string) => {
        if (!isCurrent()) return
        try {
          captureSelection(rendition, cfiRange)
        } catch (e) {
          console.error("Selection error:", e)
        }
      }

      const handleClick = () => {
        if (!isCurrent()) return
        setSelection(null)
      }

      const handleKeyDown = (event: KeyboardEvent) => {
        if (!isCurrent()) return
        dismissSelectionOnEscape(event)
        if (isEditableTarget(document.activeElement)) return
        switch (event.key) {
          case "ArrowRight":
          case "PageDown":
            event.preventDefault()
            rendition.next()
            break
          case "ArrowLeft":
          case "PageUp":
            event.preventDefault()
            rendition.prev()
            break
        }
      }

      rendition.on("relocated", handleRelocated)
      rendition.on("selected", handleSelected)
      rendition.on("click", handleClick)
      rendition.on("keydown", handleKeyDown)

      return () => {
        const off = (rendition as unknown as { off?: (event: string, listener: (...args: any[]) => void) => void }).off
        if (typeof off === "function") {
          off.call(rendition, "relocated", handleRelocated)
          off.call(rendition, "selected", handleSelected)
          off.call(rendition, "click", handleClick)
          off.call(rendition, "keydown", handleKeyDown)
        }
      }
    },
    [captureSelection, dismissSelectionOnEscape]
  )

  // Dispatch loading event when starting
  useEffect(() => {
    if (url) {
      window.dispatchEvent(
        new CustomEvent("epub-loading", {
          detail: { documentId }
        })
      )
    }
  }, [url, documentId])

  // Initialize epub.js book
  useEffect(() => {
    if (!url || !containerRef.current) return

    let mounted = true

    const initEpub = async () => {
      setIsLoading(true)
      setError(null)

      try {
        // Dynamically import epub.js for SSR compatibility
        const ePubModule = await import("epubjs")
        const ePub = ePubModule.default
        if (!mounted) return

        // Clean up previous book
        if (bookRef.current) {
          bookRef.current.destroy()
        }

        // EPUBs arrive as extensionless blob URLs. Keep the parser local until open settles.
        const book = ePub()
        try {
          await book.open(url, "epub")
          await book.ready
        } catch (error) {
          book.destroy()
          throw error
        }

        if (!mounted || !containerRef.current) {
          book.destroy()
          return
        }

        bookRef.current = book

        // Get initial settings from store
        const initialState = useDocumentWorkspaceStore.getState()
        const initialScrollMode = initialState.epubScrollMode
        const initialTheme = initialState.epubTheme
        const initialSpreadMode = initialState.epubSpreadMode
        const initialFontSize = initialState.epubFontSize
        const initialFontFamily = initialState.epubFontFamily
        const initialLineHeight = initialState.epubLineHeight
        prevLayoutRef.current = {
          epubScrollMode: initialScrollMode,
          epubSpreadMode: initialSpreadMode,
          epubFontSize: initialFontSize,
          epubFontFamily: initialFontFamily,
          epubLineHeight: initialLineHeight
        }

        // Create rendition with current scroll mode and spread
        const rendition = book.renderTo(containerRef.current, {
          width: "100%",
          height: "100%",
          spread: initialSpreadMode,
          flow: initialScrollMode === "continuous" ? "scrolled" : "paginated"
        })

        renditionCleanupRef.current?.()
        renditionCleanupRef.current = null
        renditionRef.current = rendition

        // Load navigation
        await book.loaded.navigation
        if (!mounted) return

        // Extract TOC and store directly in Zustand + emit legacy event
        const navigation = book.navigation
        const navToc = navigation?.toc ?? []
        tocRef.current = navToc
        setToc(navToc)

        const tocItems = convertNavToTocItems(navToc)
        setEpubTocForDocument(documentId, tocItems)
        window.dispatchEvent(
          new CustomEvent("epub-outline-ready", {
            detail: { documentId, items: tocItems }
          })
        )

        // Register all themes with typography overrides before first paint
        const typographyOverrides = buildTypographyOverrides(initialFontFamily, initialFontSize, initialLineHeight)
        Object.entries(EPUB_THEMES).forEach(([name, styles]) => {
          rendition.themes.register(name, {
            ...styles,
            body: {
              ...styles.body,
              ...typographyOverrides
            }
          })
        })
        rendition.themes.select(initialTheme)

        // Attach event handlers before displaying
        renditionCleanupRef.current = attachRenditionListeners(rendition, book, navToc)

        // Display the book immediately without waiting for full-book locations indexing
        const savedCfi = initialState.currentCfi
        if (savedCfi) {
          await rendition.display(savedCfi)
        } else {
          await rendition.display()
        }

        if (!mounted) {
          renditionCleanupRef.current?.()
          renditionCleanupRef.current = null
          rendition.destroy()
          book.destroy()
          return
        }

        setRenditionGeneration((gen) => gen + 1)
        setIsLoading(false)
        const spineCount = (book.spine as any)?.length ?? 0
        onLoadSuccess?.({
          chapterCount: spineCount,
          toc: navToc
        })

        // Generate locations asynchronously after initial paint (1024 chars per location is ~6x faster than 150)
        locationsReadyRef.current = false
        if (typeof book.locations?.generate === "function") {
          void Promise.resolve(book.locations.generate(1024))
            .then(() => {
              if (!mounted || bookRef.current !== book) return
              locationsReadyRef.current = true
              const totalLocations = book.locations.length()
              if (totalLocations > 0) {
                setTotalPages(totalLocations)
              }
              const loc = renditionRef.current?.currentLocation() as RelocatedLocation | undefined
              if (loc?.start?.cfi) {
                const store = useDocumentWorkspaceStore.getState()
                applyRelocatedLocation(book, loc, {
                  setCurrentCfi: store.setCurrentCfi,
                  setCurrentPercentage: store.setCurrentPercentage,
                  setCurrentPage: (page) => {
                    relocatedPageRef.current = page
                    store.setCurrentPage(page)
                  }
                })
              }
            })
            .catch(() => {
              // Locations indexing is optional; chapter navigation still works
            })
        }
      } catch (err) {
        if (mounted) {
          const error = err instanceof Error ? err : new Error("Failed to load EPUB")
          setError(error.message)
          setIsLoading(false)
          onLoadError?.(error)
        }
      }
    }

    initEpub()

    return () => {
      mounted = false
      locationsReadyRef.current = false
      renditionCleanupRef.current?.()
      renditionCleanupRef.current = null
      if (renditionRef.current) {
        renditionRef.current.destroy()
        renditionRef.current = null
      }
      if (bookRef.current) {
        bookRef.current.destroy()
        bookRef.current = null
      }
    }
  }, [attachRenditionListeners, documentId, setEpubTocForDocument, setTotalPages, url])

  // Listen for navigation events from TOC (href-based)
  useEffect(() => {
    const handleNavigate = (e: CustomEvent<{ href: string; documentId: number }>) => {
      if (e.detail.documentId !== documentId) return

      const rendition = renditionRef.current
      if (rendition) {
        rendition.display(e.detail.href)
      }
    }

    window.addEventListener("epub-navigate", handleNavigate as EventListener)

    return () => {
      window.removeEventListener("epub-navigate", handleNavigate as EventListener)
    }
  }, [documentId])

  // Listen for CFI navigation events (from annotations panel)
  useEffect(() => {
    const handleNavigateCfi = (e: CustomEvent<{ cfi: string; documentId: number }>) => {
      if (e.detail.documentId !== documentId) return

      const rendition = renditionRef.current
      if (rendition) {
        rendition.display(e.detail.cfi)
      }
    }

    window.addEventListener("epub-navigate-cfi", handleNavigateCfi as EventListener)

    return () => {
      window.removeEventListener("epub-navigate-cfi", handleNavigateCfi as EventListener)
    }
  }, [documentId])

  // Listen for step-page events from outer DocumentViewer keyboard & toolbar buttons
  useEffect(() => {
    const handleStepPage = (e: Event) => {
      const direction = (e as CustomEvent<{ direction?: "next" | "prev" }>).detail?.direction
      const rendition = renditionRef.current
      if (!rendition || !direction) return
      if (direction === "next") rendition.next()
      else rendition.prev()
    }
    window.addEventListener("epub-step-page", handleStepPage)
    return () => window.removeEventListener("epub-step-page", handleStepPage)
  }, [])

  // Render highlights from annotations
  // renditionGeneration increments on every rendition recreation (scroll, spread, font, line-height)
  useEffect(() => {
    const rendition = renditionRef.current
    if (!rendition || isLoading) return

    const addedCfis: string[] = []

    annotations
      .filter((ann): ann is Annotation & { location: string } =>
        typeof ann.location === "string" &&
        ann.documentId === documentId &&
        ann.annotationType === "highlight"
      )
      .forEach((ann) => {
        try {
          rendition.annotations.highlight(
            ann.location,
            { id: ann.id },
            () => {
              const store = useDocumentWorkspaceStore.getState()
              store.setFocusedAnnotationId(ann.id)
              store.setActiveRightTab("annotations")
            },
            `highlight-${ann.color}`,
            { fill: HIGHLIGHT_COLORS[ann.color], "fill-opacity": "1" }
          )
          addedCfis.push(ann.location)
        } catch (e) {
          console.debug("Could not render highlight:", ann.id, e)
        }
      })

    return () => {
      addedCfis.forEach((cfi) => {
        try {
          rendition.annotations.remove(cfi, "highlight")
        } catch {
          // Ignore cleanup errors
        }
      })
    }
  }, [annotations, documentId, isLoading, renditionGeneration])

  // Handle EXPLICIT navigation via store's currentPage (guarding against relocated feedback snap-back!)
  useEffect(() => {
    if (relocatedPageRef.current === currentPage) {
      relocatedPageRef.current = null
      return
    }
    const book = bookRef.current
    const rendition = renditionRef.current
    if (!book || !rendition || isLoading || !locationsReadyRef.current) return

    const cfi = book.locations.cfiFromLocation(currentPage - 1)
    if (cfi) {
      rendition.display(cfi)
    }
  }, [currentPage, isLoading])

  // Handle theme changes without recreating the rendition or detaching listeners
  useEffect(() => {
    const rendition = renditionRef.current
    if (!rendition || isLoading) return

    rendition.themes.select(epubTheme)
  }, [epubTheme, isLoading, renditionGeneration])

  // Track initial layout values to skip redundant recreation on initial mount
  const prevLayoutRef = useRef({
    epubScrollMode,
    epubSpreadMode,
    epubFontSize,
    epubFontFamily,
    epubLineHeight
  })

  // Handle layout changes that require re-rendering the book
  // (scroll mode, spread mode, font size, font family, line height)
  useEffect(() => {
    const prev = prevLayoutRef.current
    const changed =
      prev.epubScrollMode !== epubScrollMode ||
      prev.epubSpreadMode !== epubSpreadMode ||
      prev.epubFontSize !== epubFontSize ||
      prev.epubFontFamily !== epubFontFamily ||
      prev.epubLineHeight !== epubLineHeight
    prevLayoutRef.current = {
      epubScrollMode,
      epubSpreadMode,
      epubFontSize,
      epubFontFamily,
      epubLineHeight
    }
    if (!changed) return

    const book = bookRef.current
    const rendition = renditionRef.current
    if (!book || !rendition || isLoading || !containerRef.current) return

    let active = true
    const currentLocation = rendition.currentLocation()
    const storeState = useDocumentWorkspaceStore.getState()
    const currentCfiFromStore = storeState.currentCfi
    const activeTheme = storeState.epubTheme

    renditionCleanupRef.current?.()
    renditionCleanupRef.current = null
    rendition.destroy()

    const newRendition = book.renderTo(containerRef.current, {
      width: "100%",
      height: "100%",
      spread: epubSpreadMode,
      flow: epubScrollMode === "continuous" ? "scrolled" : "paginated"
    })

    renditionRef.current = newRendition

    const typographyOverrides = buildTypographyOverrides(
      epubFontFamily,
      epubFontSize,
      epubLineHeight
    )
    Object.entries(EPUB_THEMES).forEach(([name, styles]) => {
      newRendition.themes.register(name, {
        ...styles,
        body: {
          ...styles.body,
          ...typographyOverrides
        }
      })
    })

    newRendition.themes.select(activeTheme)

    // Re-attach FULL listener suite (including chapter title/href tracking + keyboard navigation)
    renditionCleanupRef.current = attachRenditionListeners(newRendition, book, tocRef.current)

    const targetCfi = currentCfiFromStore || (currentLocation as any)?.start?.cfi
    const displayPromise = targetCfi
      ? newRendition.display(targetCfi)
      : newRendition.display()
    void Promise.resolve(displayPromise).then(() => {
      if (active && renditionRef.current === newRendition) {
        setRenditionGeneration((gen) => gen + 1)
      }
    })

    return () => {
      active = false
    }
  }, [
    attachRenditionListeners,
    epubScrollMode,
    epubSpreadMode,
    epubFontSize,
    epubFontFamily,
    epubLineHeight,
    isLoading
  ])

  if (!url) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <DesignSystemAlert
          variant="warning"
          title={t("option:documentWorkspace.noUrl", "No document URL")}
        >
          {t(
            "option:documentWorkspace.selectDocument",
            "Please select a document to view"
          )}
        </DesignSystemAlert>
      </div>
    )
  }

  if (error) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <DesignSystemAlert
          variant="error"
          title={t("option:documentWorkspace.loadError", "Failed to load EPUB")}
        >
          {error}
        </DesignSystemAlert>
      </div>
    )
  }

  return (
    <div className="relative h-full w-full">
      {/* Loading overlay */}
      {isLoading && (
        <div className="absolute inset-0 z-10 flex items-center justify-center bg-surface/80">
          <div className="flex flex-col items-center gap-2">
            <Spin size="large" />
            <div className="text-sm text-text-muted">
              {t("option:documentWorkspace.loading", "Loading...")}
            </div>
          </div>
        </div>
      )}

      {/* Search overlay */}
      <EpubSearch bookRef={bookRef} renditionRef={renditionRef} />

      {/* epub.js needs an explicit container height. */}
      <div ref={containerRef} className="h-full w-full" style={{ minHeight: "400px" }} />

      {/* Text Selection Popover */}
      {selection && selection.text.length > 0 && (
        <TextSelectionPopover
          key={`${documentId}-${selection.cfi}`}
          documentId={documentId}
          text={selection.text}
          position={{
            x: selection.rect.left + selection.rect.width / 2 - 80,
            y: selection.rect.bottom + 8
          }}
          onClose={clearSelection}
          epubCfi={selection.cfi}
        />
      )}

    </div>
  )
}

export default EpubViewer
