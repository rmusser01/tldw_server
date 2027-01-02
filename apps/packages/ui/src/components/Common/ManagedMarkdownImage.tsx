import React from "react"

import {
  acquireFlashcardAssetObjectUrl,
  releaseFlashcardAssetObjectUrl
} from "@/services/flashcard-assets"

interface ManagedMarkdownImageProps {
  /** Cache key handed to `acquire`/`release` (flashcard asset UUID or note attachment path). */
  assetKey: string
  alt?: string
  className?: string
  acquire?: (key: string) => Promise<string>
  release?: (key: string) => void
}

export const ManagedMarkdownImage: React.FC<ManagedMarkdownImageProps> = ({
  assetKey,
  alt,
  className = "my-2 max-w-full rounded-md border border-border",
  acquire = acquireFlashcardAssetObjectUrl,
  release = releaseFlashcardAssetObjectUrl
}) => {
  const [src, setSrc] = React.useState<string | null>(null)
  const [error, setError] = React.useState<string | null>(null)

  React.useEffect(() => {
    let mounted = true
    setSrc(null)
    setError(null)

    void acquire(assetKey)
      .then((objectUrl) => {
        if (!mounted) return
        setSrc(objectUrl)
      })
      .catch((err: unknown) => {
        if (!mounted) return
        setError(err instanceof Error ? err.message : "Unable to load image.")
      })

    return () => {
      mounted = false
      release(assetKey)
    }
  }, [assetKey, acquire, release])

  if (error) {
    return (
      <span className="inline-flex max-w-full flex-wrap items-center gap-2 rounded-lg border border-border bg-surface2 px-2 py-1 text-caption [overflow-wrap:anywhere] text-text-muted">
        {`Image unavailable: ${alt || "image"}`}
      </span>
    )
  }

  if (!src) {
    return (
      <span className="inline-flex max-w-full flex-wrap items-center gap-2 rounded-lg border border-border bg-surface2 px-2 py-1 text-caption [overflow-wrap:anywhere] text-text-muted">
        Loading image...
      </span>
    )
  }

  return (
    <img
      src={src}
      alt={alt || ""}
      loading="lazy"
      className={className}
    />
  )
}

export default ManagedMarkdownImage
