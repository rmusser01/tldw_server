import React from "react"
import { useStorage } from "@plasmohq/storage/hook"

const Markdown = React.lazy(() => import("../Markdown"))

type Props = {
  message: string
  nestHeadings?: boolean
  headingOffset?: number
  isNormalMessage?: boolean
}

export const HumanMessage = ({ message, nestHeadings, headingOffset }: Props) => {
   const [useMarkdownForUserMessage] = useStorage("useMarkdownForUserMessage", false)

   if(useMarkdownForUserMessage) {
    return (
      <React.Suspense fallback={<span className="whitespace-pre-wrap">{message}</span>}>
        <Markdown
          message={message}
          nestHeadings={nestHeadings}
          headingOffset={headingOffset}
          className="break-words prose-p:leading-relaxed prose-pre:p-0 max-w-none"
        />
      </React.Suspense>
    )
   }

  return <span className="whitespace-pre-wrap">{message}</span>
}
