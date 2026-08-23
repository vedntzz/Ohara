"use client";

import { useState } from "react";

/**
 * SearchBar — prominent search input with submit button.
 *
 * Renders a form with a text input and search button.
 * Disables interaction while a search is in progress (loading=true).
 * Calls onSearch(query) on form submission with trimmed input.
 *
 * @param {Function} onSearch — callback invoked with the query string.
 * @param {boolean} loading — when true, disables input and shows spinner.
 */
export default function SearchBar({ onSearch, loading }) {
  const [query, setQuery] = useState("");

  /**
   * handleSubmit — prevents default form reload and triggers search
   * only if the query is non-empty after trimming whitespace.
   */
  const handleSubmit = (e) => {
    e.preventDefault();
    if (query.trim()) onSearch(query.trim());
  };

  return (
    <form onSubmit={handleSubmit} className="flex gap-3">
      <input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask a question about your documentation..."
        className="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-4 py-3 text-gray-100 placeholder-gray-500 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition-colors"
        disabled={loading}
      />
      <button
        type="submit"
        disabled={loading || !query.trim()}
        className="px-6 py-3 bg-indigo-600 hover:bg-indigo-500 disabled:bg-gray-700 disabled:text-gray-500 rounded-lg font-medium transition-colors flex items-center gap-2 cursor-pointer"
      >
        {loading ? (
          <span className="inline-block w-4 h-4 border-2 border-gray-400 border-t-transparent rounded-full animate-spin" />
        ) : (
          "Search"
        )}
      </button>
    </form>
  );
}
