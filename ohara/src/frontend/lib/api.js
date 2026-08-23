/**
 * API client for communicating with the Ohara FastAPI backend.
 *
 * All functions hit /api/* endpoints which Next.js rewrites
 * to http://localhost:8000/api/* via next.config.mjs.
 */

const BASE = "/api";

/**
 * Fetch the health status of the backend.
 * Returns { status, docs_count, chunks_count, index_ready }.
 */
export async function checkHealth() {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error("Health check failed");
  return res.json();
}

/**
 * Run a full search query with LLM generation and citations.
 * @param {string} query — the user's natural language question.
 * @param {number} topK — max chunks to retrieve (default 5).
 * Returns a QueryResponse with answer, raw_chunks, timing, etc.
 */
export async function search(query, topK = 5) {
  const res = await fetch(`${BASE}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Search failed");
  }
  return res.json();
}

/**
 * Compare all 4 retrieval methods (BM25, vector, hybrid, reranked)
 * side by side without LLM generation.
 * @param {string} query — the search query.
 * @param {number} topK — max chunks per method (default 5).
 * Returns { bm25: [...], vector: [...], hybrid: [...], reranked: [...] }.
 */
export async function searchCompare(query, topK = 5) {
  const res = await fetch(`${BASE}/search/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Compare failed");
  }
  return res.json();
}

/**
 * Ingest all supported files from a directory into the index.
 * @param {string} directoryPath — absolute path on the server.
 * Returns { docs_processed, total_chunks, per_doc_stats }.
 */
export async function ingestDirectory(directoryPath) {
  const res = await fetch(`${BASE}/ingest/directory`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ directory_path: directoryPath }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Ingest failed");
  }
  return res.json();
}
