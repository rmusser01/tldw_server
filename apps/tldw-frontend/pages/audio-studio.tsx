import dynamic from "next/dynamic"

const AudioStudioRoute = dynamic(() => import("@/routes/option-audio-studio"), {
  ssr: false
})

export default function AudioStudio() {
  return <AudioStudioRoute sectionEditorUrl="/audiomass/v1/index.html" />
}
