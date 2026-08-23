/**
 * HealthBadge — displays backend connection status in the header.
 *
 * Shows a green pulsing dot with chunk count when the backend is
 * reachable and has indexed documents. Shows a gray "Offline" label
 * when the health check returns null (backend unreachable).
 *
 * @param {Object|null} health — health response from GET /api/health,
 *   or null if the backend is down.
 */
export default function HealthBadge({ health }) {
  if (!health) {
    return (
      <span className="flex items-center gap-1.5 text-sm text-gray-500">
        <span className="w-2 h-2 bg-gray-500 rounded-full" />
        Offline
      </span>
    );
  }

  return (
    <span className="flex items-center gap-1.5 text-sm text-emerald-400">
      <span className="w-2 h-2 bg-emerald-400 rounded-full animate-pulse" />
      {health.index_ready ? `${health.chunks_count} chunks` : "No docs"}
    </span>
  );
}
