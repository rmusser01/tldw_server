import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { fetchRadarMonitors } from "@/services/research-radar"

export const useResearchRadar = (enabled = true) =>
  useWatchlistsQuery("radarMonitors", null, ({ signal }) => fetchRadarMonitors(signal), { enabled })
