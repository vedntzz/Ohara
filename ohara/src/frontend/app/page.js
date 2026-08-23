"use client";

import { useState, useEffect, useCallback } from "react";
import { checkHealth, search, searchCompare } from "@/lib/api";
import SearchBar from "./components/SearchBar";
import AnswerPanel from "./components/AnswerPanel";
import SourcesPanel from "./components/SourcesPanel";
import CompareView from "./components/CompareView";
import HealthBadge from "./components/HealthBadge";

/**
 * Home — root page component that orchestrates the entire search UI.
 *
 * Manages global state for health polling, search results, compare mode,
 * loading indicators, and error display. Delegates rendering to child
 * components for each UI section.
 */
export default function Home() {
  const [health, setHealth] = useState(null);
  const [result, setResult] = useState(null);
  const [compareData, setCompareData] = useState(null);
  const [compareMode, setCompareMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  /**
   * Poll backend health on mount and every 30 seconds.
   * Sets health to null if the backend is unreachable.
   */
  useEffect(() => {
    checkHealth().then(setHealth).catch(() => setHealth(null));
    const id = setInterval(() => {
      checkHealth().then(setHealth).catch(() => setHealth(null));
    }, 30000);
    return () => clearInterval(id);
  }, []);

  /**
   * handleSearch — called by SearchBar on form submit.
   * Routes to either compare or standard search based on compareMode.
   * Clears previous results and manages loading/error state.
   */
  const handleSearch = useCallback(
    async (query) => {
      setLoading(true);
      setError(null);
      setResult(null);
      setCompareData(null);
      try {
        if (compareMode) {
          const data = await searchCompare(query);
          setCompareData(data);
        } else {
          const data = await search(query);
          setResult(data);
        }
      } catch (e) {
        setError(e.message);
      } finally {
        setLoading(false);
      }
    },
    [compareMode]
  );

  /**
   * toggleCompare — switches between standard search and comparison view.
   * Clears any existing results when toggling.
   */
  const toggleCompare = () => {
    setCompareMode(!compareMode);
    setResult(null);
    setCompareData(null);
  };

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      {/* Sticky header with logo, compare toggle, and health indicator */}
      <header className="border-b border-gray-800 bg-gray-950/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center text-sm font-bold">
              O
            </div>
            <h1 className="text-xl font-semibold tracking-tight">Ohara</h1>
          </div>
          <div className="flex items-center gap-4">
            <button
              onClick={toggleCompare}
              className={`px-3 py-1.5 text-sm rounded-md border transition-colors cursor-pointer ${
                compareMode
                  ? "border-indigo-500 bg-indigo-500/10 text-indigo-400"
                  : "border-gray-700 text-gray-400 hover:border-gray-500"
              }`}
            >
              {compareMode ? "Compare ON" : "Compare"}
            </button>
            <HealthBadge health={health} />
          </div>
        </div>
      </header>

      {/* Centered search bar */}
      <div className="max-w-3xl mx-auto px-6 pt-12 pb-6">
        <SearchBar onSearch={handleSearch} loading={loading} />
      </div>

      {/* Error banner */}
      {error && (
        <div className="max-w-3xl mx-auto px-6 pb-4">
          <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-red-400 text-sm">
            {error}
          </div>
        </div>
      )}

      {/* Standard search results: answer panel left, sources panel right */}
      {result && (
        <div className="max-w-7xl mx-auto px-6 pb-12 grid grid-cols-1 lg:grid-cols-5 gap-6">
          <div className="lg:col-span-3">
            <AnswerPanel response={result} />
          </div>
          <div className="lg:col-span-2">
            <SourcesPanel chunks={result.raw_chunks} />
          </div>
        </div>
      )}

      {/* Compare view: 4-column retrieval method comparison */}
      {compareData && (
        <div className="max-w-7xl mx-auto px-6 pb-12">
          <CompareView data={compareData} />
        </div>
      )}

      {/* Empty state shown before any search */}
      {!result && !compareData && !loading && !error && (
        <div className="text-center text-gray-600 pt-16">
          <p className="text-lg">Search your internal documentation</p>
          <p className="text-sm mt-2">
            {health?.index_ready
              ? `${health.chunks_count} chunks indexed`
              : "No documents ingested yet"}
          </p>
        </div>
      )}
    </div>
  );
}
