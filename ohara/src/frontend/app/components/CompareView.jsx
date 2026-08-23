/**
 * CompareView — side-by-side comparison of all 4 retrieval methods.
 *
 * Renders a responsive grid (1 col mobile, 2 col tablet, 4 col desktop)
 * with each column showing results from one retrieval method:
 * BM25, Vector, Hybrid, and Reranked.
 *
 * Each column header is color-coded to visually distinguish methods.
 *
 * @param {Object} data — CompareResponse with bm25, vector, hybrid, reranked arrays.
 */

/** Configuration for each retrieval method column. */
const METHODS = [
  { key: "bm25", label: "BM25", color: "text-blue-400" },
  { key: "vector", label: "Vector", color: "text-purple-400" },
  { key: "hybrid", label: "Hybrid", color: "text-teal-400" },
  { key: "reranked", label: "Reranked", color: "text-indigo-400" },
];

export default function CompareView({ data }) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
      {METHODS.map(({ key, label, color }) => (
        <MethodColumn
          key={key}
          label={label}
          color={color}
          results={data[key] || []}
        />
      ))}
    </div>
  );
}

/**
 * MethodColumn — a single column in the compare grid for one retrieval method.
 *
 * Shows the method name, result count, and a list of CompareChunk cards.
 * Displays "No results" when the method returned an empty list.
 *
 * @param {string} label — display name for the retrieval method.
 * @param {string} color — Tailwind text color class for the header.
 * @param {Array} results — array of result dicts from the compare endpoint.
 */
function MethodColumn({ label, color, results }) {
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4">
      <h3 className={`text-sm font-semibold ${color} uppercase mb-3`}>
        {label}
        <span className="text-gray-600 text-xs ml-2 normal-case">
          ({results.length} results)
        </span>
      </h3>
      <div className="space-y-2">
        {results.map((r, i) => (
          <CompareChunk key={r.chunk_id || i} chunk={r} rank={i + 1} />
        ))}
        {results.length === 0 && (
          <p className="text-xs text-gray-600 italic">No results</p>
        )}
      </div>
    </div>
  );
}

/**
 * CompareChunk — compact card for a single chunk in the compare view.
 *
 * Shows the rank number, source filename, relevance score, and a
 * 3-line preview of the chunk content. Designed to be small enough
 * that 4 columns fit side-by-side.
 *
 * @param {Object} chunk — flat result dict with chunk_id, content, score, source_path.
 * @param {number} rank — 1-based display rank within this method's results.
 */
function CompareChunk({ chunk, rank }) {
  /** Extract the filename from the full server-side path. */
  const filename = (chunk.source_path || "").split("/").pop();

  return (
    <div className="border border-gray-800 rounded p-2">
      <div className="flex items-center gap-2 text-xs">
        <span className="font-mono text-gray-600">#{rank}</span>
        <span className="text-gray-300 truncate flex-1">{filename}</span>
        <span className="font-mono text-indigo-400/70">
          {typeof chunk.score === "number" ? chunk.score.toFixed(3) : "\u2014"}
        </span>
      </div>
      <p className="text-xs text-gray-500 mt-1 line-clamp-3 leading-relaxed">
        {chunk.content}
      </p>
    </div>
  );
}
