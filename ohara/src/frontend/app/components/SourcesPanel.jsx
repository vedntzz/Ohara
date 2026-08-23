"use client";

import { useState } from "react";

/**
 * SourcesPanel — sidebar listing all retrieved chunks with relevance scores.
 *
 * Renders an ordered list of ChunkCard components, each showing the
 * source filename, section hierarchy, retrieval score, and method.
 * Each card is expandable to reveal the full chunk content.
 *
 * @param {Array} chunks — list of RetrievalResult objects from raw_chunks.
 */
export default function SourcesPanel({ chunks }) {
  if (!chunks || chunks.length === 0) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-lg p-6">
        <p className="text-gray-500 text-sm">No sources retrieved</p>
      </div>
    );
  }

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4 space-y-2">
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wide mb-2">
        Sources ({chunks.length})
      </h3>
      {chunks.map((r, i) => (
        <ChunkCard key={r.chunk.chunk_id || i} result={r} rank={i + 1} />
      ))}
    </div>
  );
}

/**
 * ChunkCard — expandable card for a single retrieved chunk.
 *
 * Collapsed view shows: rank number, filename, section breadcrumb,
 * relevance score, and retrieval method. Clicking expands to show
 * the full chunk content in a monospace pre block, plus token count
 * and chunking strategy metadata.
 *
 * @param {Object} result — a RetrievalResult with chunk, score, retrieval_method.
 * @param {number} rank — 1-based display rank.
 */
function ChunkCard({ result, rank }) {
  const [expanded, setExpanded] = useState(false);
  const { chunk, score, retrieval_method } = result;
  const { metadata } = chunk;

  /** Extract just the filename from the full source path. */
  const filename = metadata.source_path.split("/").pop();

  return (
    <div className="border border-gray-800 rounded-md overflow-hidden">
      {/* Collapsed header row — click to toggle expansion */}
      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full text-left px-3 py-2 hover:bg-gray-800/50 transition-colors flex items-center gap-2 cursor-pointer"
      >
        <span className="text-xs font-mono text-gray-600 w-5">#{rank}</span>
        <span className="text-sm text-gray-300 flex-1 truncate">
          {filename}
        </span>
        {metadata.section_hierarchy.length > 0 && (
          <span className="text-xs text-gray-600 truncate max-w-32">
            {metadata.section_hierarchy.join(" > ")}
          </span>
        )}
        <span className="text-xs font-mono text-indigo-400/70">
          {score.toFixed(3)}
        </span>
        <span className="text-xs text-gray-600">{retrieval_method}</span>
        <ChevronIcon expanded={expanded} />
      </button>

      {/* Expanded content: full chunk text and metadata */}
      {expanded && (
        <div className="px-3 pb-3 border-t border-gray-800">
          <pre className="text-xs text-gray-400 font-mono whitespace-pre-wrap mt-2 max-h-48 overflow-y-auto leading-relaxed">
            {chunk.content}
          </pre>
          <div className="mt-2 text-xs text-gray-600">
            {chunk.token_count} tokens &middot; {chunk.chunking_strategy}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * ChevronIcon — small arrow that rotates 180 degrees when expanded.
 *
 * @param {boolean} expanded — controls the rotation direction.
 */
function ChevronIcon({ expanded }) {
  return (
    <svg
      className={`w-3 h-3 text-gray-500 transition-transform ${
        expanded ? "rotate-180" : ""
      }`}
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
    >
      <path
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth={2}
        d="M19 9l-7 7-7-7"
      />
    </svg>
  );
}
