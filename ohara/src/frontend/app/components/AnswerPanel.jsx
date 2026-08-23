"use client";

import ConfidenceBadge from "./ConfidenceBadge";
import FaithfulnessBar from "./FaithfulnessBar";

/**
 * AnswerPanel — displays the LLM-generated answer with metadata.
 *
 * Shows the full answer with inline citation superscripts, a
 * confidence badge, faithfulness progress bar, staleness warning
 * banner, numbered citation list, and flagged claims section.
 *
 * When answer is null (confidence too low), shows a fallback message.
 *
 * @param {Object} response — full QueryResponse from POST /api/search.
 */
export default function AnswerPanel({ response }) {
  const { answer, retrieval_time_ms, generation_time_ms } = response;

  if (!answer) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-lg p-6">
        <p className="text-gray-400">
          Confidence too low to generate an answer. Try a more specific
          question.
        </p>
        <p className="text-xs text-gray-600 mt-2">
          Retrieval: {retrieval_time_ms}ms
        </p>
      </div>
    );
  }

  const {
    answer_text,
    citations,
    confidence,
    faithfulness_score,
    flagged_claims,
    staleness_warning,
  } = answer;

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-6 space-y-4">
      {/* Yellow banner warning about stale/outdated source documents */}
      {staleness_warning && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-md px-3 py-2 text-amber-400 text-sm">
          {staleness_warning}
        </div>
      )}

      {/* Row of metadata badges: confidence level, faithfulness bar, timing */}
      <div className="flex items-center gap-3 flex-wrap">
        <ConfidenceBadge level={confidence} />
        <FaithfulnessBar score={faithfulness_score} />
        <span className="text-xs text-gray-600 ml-auto">
          {retrieval_time_ms}ms retrieval + {generation_time_ms}ms generation
        </span>
      </div>

      {/* Main answer text with inline citation superscripts and flagged highlighting */}
      <div className="text-gray-200 leading-relaxed">
        <AnnotatedAnswer
          text={answer_text}
          citations={citations}
          flaggedClaims={flagged_claims}
        />
      </div>

      {/* Numbered list of citations with source file and section info */}
      {citations.length > 0 && (
        <div className="border-t border-gray-800 pt-3 mt-3">
          <h4 className="text-xs font-semibold text-gray-500 uppercase mb-2">
            Citations
          </h4>
          <ol className="space-y-1 text-sm">
            {citations.map((c, i) => (
              <CitationItem key={i} citation={c} index={i} />
            ))}
          </ol>
        </div>
      )}

      {/* Orange-highlighted list of claims the NLI model flagged as unsupported */}
      {flagged_claims.length > 0 && (
        <div className="border-t border-gray-800 pt-3">
          <h4 className="text-xs font-semibold text-orange-500 uppercase mb-2">
            Potentially Unsupported Claims
          </h4>
          <ul className="space-y-1 text-sm">
            {flagged_claims.map((claim, i) => (
              <li
                key={i}
                className="text-orange-300/80 bg-orange-500/5 rounded px-2 py-1"
              >
                {claim}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/**
 * CitationItem — renders a single numbered citation with source metadata.
 *
 * Displays the claim text, the source filename (extracted from full path),
 * and the section hierarchy if available.
 *
 * @param {Object} citation — Citation object with claim_text, source_path, section_hierarchy.
 * @param {number} index — zero-based index used for the display number.
 */
function CitationItem({ citation, index }) {
  const filename = citation.source_path.split("/").pop();
  const section = citation.section_hierarchy.length > 0
    ? ` > ${citation.section_hierarchy.join(" > ")}`
    : "";

  return (
    <li className="text-gray-400">
      <span className="text-indigo-400 font-mono text-xs mr-1">
        [{index + 1}]
      </span>
      <span className="text-gray-300">{citation.claim_text}</span>
      <span className="text-gray-600 ml-1">
        — {filename}{section}
      </span>
    </li>
  );
}

/**
 * AnnotatedAnswer — renders answer text with citation superscripts and
 * orange highlighting on flagged claims.
 *
 * Splits the answer into sentences, looks up each sentence in the
 * citation map to attach a superscript number, and checks the flagged
 * set to apply a warning background color.
 *
 * @param {string} text — the cleaned answer text.
 * @param {Array} citations — list of Citation objects.
 * @param {Array} flaggedClaims — list of claim strings flagged by NLI.
 */
function AnnotatedAnswer({ text, citations, flaggedClaims }) {
  if (!citations.length) return <p>{text}</p>;

  /** Map from claim_text → display number for superscript lookup. */
  const citationMap = new Map();
  citations.forEach((c, i) => {
    if (c.claim_text) citationMap.set(c.claim_text, i + 1);
  });

  /** Set of flagged claim strings for O(1) membership check. */
  const flaggedSet = new Set(flaggedClaims || []);

  /** Split on sentence-ending punctuation followed by whitespace. */
  const sentences = text.split(/(?<=[.!?])\s+/);

  return (
    <p>
      {sentences.map((sentence, i) => {
        const citNum = citationMap.get(sentence);
        const isFlagged = flaggedSet.has(sentence);
        return (
          <span key={i}>
            <span
              className={isFlagged ? "bg-orange-500/10 rounded px-0.5" : ""}
              title={isFlagged ? "Potentially unsupported claim" : undefined}
            >
              {sentence}
            </span>
            {citNum && (
              <sup
                className="text-indigo-400 font-mono text-xs ml-0.5 cursor-default"
                title={citations[citNum - 1].source_path}
              >
                [{citNum}]
              </sup>
            )}
            {i < sentences.length - 1 && " "}
          </span>
        );
      })}
    </p>
  );
}
