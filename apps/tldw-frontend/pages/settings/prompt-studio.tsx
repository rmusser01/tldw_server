import { RouteRedirect } from "@web/components/navigation/RouteRedirect"

export default function PromptStudioSettingsRedirectPage() {
  return <RouteRedirect to="/prompts?tab=studio&settings=1" />
}
