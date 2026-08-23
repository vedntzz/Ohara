/**
 * ConfidenceBadge — colored pill showing HIGH / MEDIUM / LOW confidence.
 *
 * Maps the confidence level to a color scheme:
 *   HIGH   → green border and text
 *   MEDIUM → amber border and text
 *   LOW    → red border and text
 *
 * @param {string} level — one of "HIGH", "MEDIUM", "LOW".
 */

const STYLES = {
  HIGH: "bg-emerald-500/10 text-emerald-400 border-emerald-500/30",
  MEDIUM: "bg-amber-500/10 text-amber-400 border-amber-500/30",
  LOW: "bg-red-500/10 text-red-400 border-red-500/30",
};

export default function ConfidenceBadge({ level }) {
  const style = STYLES[level] || STYLES.LOW;

  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 text-xs font-semibold rounded border ${style}`}
    >
      {level}
    </span>
  );
}
