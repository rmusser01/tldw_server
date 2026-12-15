import dynamic from "next/dynamic"

const RouteRedirect = dynamic(
  () =>
    import("@web/components/navigation/RouteRedirect").then(
      (mod) => mod.RouteRedirect
    ),
  { ssr: false }
)

export default function ItemsRedirectPage() {
  return <RouteRedirect to="/reading" />
}
