import dynamic from "next/dynamic"
import RouteChunkLoading from "@web/components/navigation/RouteChunkLoading"
import { withPageTitle } from "@web/components/navigation/withPageTitle"

const Companion = dynamic(() => import("@/routes/option-companion"), {
  ssr: false,
  loading: () => (
    <RouteChunkLoading
      eyebrow="Companion Memory & Goals"
      title="Loading Companion Memory & Goals"
      description="Preparing your goals, knowledge cards, and reflections."
      testId="companion-route-loading"
    />
  )
})

export default withPageTitle("Companion Memory & Goals", Companion)
