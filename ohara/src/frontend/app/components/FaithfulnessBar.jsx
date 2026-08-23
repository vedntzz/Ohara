/**
 * FaithfulnessBar — horizontal progress bar showing NLI faithfulness score.
 *
 * Converts the 0-1 float score to a percentage and renders a
 * colored bar inside a dark track. Color thresholds:
 *   >= 80% → green (well-supported answer)
 *   >= 50% → amber (partially supported)
 *   < 50%  → red (poorly supported)
 *
 * @param {number} score — faithfulness score between 0.0 and 1.0.
 */
export default function FaithfulnessBar({ score }) {
  const pct = Math.round(score * 100);

  /**
   * pickColor — selects the Tailwind background class based on
   * the percentage threshold for visual feedback.
   */
  const color =
    pct >= 80 ? "bg-emerald-500" : pct >= 50 ? "bg-amber-500" : "bg-red-500";

  return (
    <div className="flex items-center gap-2 text-xs text-gray-400">
      <span>Faith:</span>
      <div className="w-20 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div
          className={`h-full ${color} rounded-full transition-all`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="font-mono">{pct}%</span>
    </div>
  );
}
