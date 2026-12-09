import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart2,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Download,
  Keyboard,
  LayoutList,
  Search,
  X,
} from 'lucide-react';
import TopBar from './components/TopBar';

const PAGE_SIZE = 50;

function formatFeatureName(key) {
  return key.replace(/_/g, ' ');
}

function summarizeRecord(rec) {
  if (!rec) return null;
  const keys = Object.keys(rec).filter((k) => rec[k] !== null && rec[k] !== '');
  const priority = ['business_name', 'name', 'business_address', 'address', 'country'];
  const picked = [];
  priority.forEach((p) => {
    const match = keys.find((k) => k.toLowerCase().includes(p));
    if (match && !picked.includes(match)) picked.push(match);
  });
  if (picked.length === 0) picked.push(...keys.slice(0, 2));
  return picked
    .slice(0, 2)
    .map((k) => rec[k])
    .join(' · ');
}

function StatusBadge({ decision }) {
  const styles =
    decision === 'MATCH'
      ? 'border-[var(--green-bd)] bg-[var(--green-bg)] text-[var(--green)]'
      : decision === 'REVIEW'
      ? 'border-[var(--amber-bd)] bg-[var(--amber-bg)] text-[var(--amber)]'
      : 'border-[var(--red-bd)] bg-[var(--red-bg)] text-[var(--red)]';
  const dot =
    decision === 'MATCH' ? 'bg-[#22C55E]' : decision === 'REVIEW' ? 'bg-[#F59E0B]' : 'bg-[#EF4444]';

  return (
    <span className={`inline-flex items-center gap-1.5 border px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-[0.06em] ${styles}`}>
      <span className={`h-1.5 w-1.5 ${dot}`} />
      {decision}
    </span>
  );
}

function PairInspector({ pair, onReviewAction }) {
  if (!pair) {
    return (
      <div className="flex h-full min-h-[420px] items-center justify-center p-8 font-mono text-xs text-[var(--muted)]">
        Select a record pair from the table to inspect normalized keys, attribute diffs, and similarity vectors.
      </div>
    );
  }

  const recA = pair.record_a_data || {};
  const recB = pair.record_b_data || {};
  const allCols = Array.from(new Set([...Object.keys(recA), ...Object.keys(recB)]));
  const features = pair.features || {};
  const featureEntries = Object.entries(features).sort(([, a], [, b]) => {
    const aNull = a === null || a === undefined || Number.isNaN(a);
    const bNull = b === null || b === undefined || Number.isNaN(b);
    if (aNull !== bNull) return aNull ? 1 : -1;
    return 0;
  });

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[var(--ink)] bg-[var(--paper)] px-4 py-3">
        <div>
          <div className="flex items-center gap-2 font-mono text-xs font-bold text-[var(--ink)]">
            <span>{pair.record_a_id}</span>
            <span className="text-[var(--hot)]">↔</span>
            <span>{pair.record_b_id}</span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--muted)] tabular-nums">
            <span className="font-bold text-[var(--ink)]">p = {(pair.probability * 100).toFixed(1)}%</span>
            <StatusBadge decision={pair.decision} />
            {pair.human_reviewed && (
              <span className="border border-[var(--line-soft)] bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--muted)]">
                HUMAN VERDICT · model score {((pair.model_probability ?? pair.probability) * 100).toFixed(1)}%
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {pair.decision !== 'MATCH' && (
            <button
              type="button"
              onClick={() => onReviewAction(pair.id, 'MATCH')}
              className="inline-flex items-center gap-1 border border-[var(--green-bd)] bg-[var(--green-bg)] px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-[0.06em] text-[var(--green)] transition-colors hover:bg-[var(--green)] hover:text-white"
            >
              <Check className="h-3 w-3" /> Match
            </button>
          )}
          {pair.decision !== 'NON_MATCH' && (
            <button
              type="button"
              onClick={() => onReviewAction(pair.id, 'NON_MATCH')}
              className="inline-flex items-center gap-1 border border-[var(--red-bd)] bg-[var(--red-bg)] px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-[0.06em] text-[var(--red)] transition-colors hover:bg-[var(--red)] hover:text-white"
            >
              <X className="h-3 w-3" /> Reject
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {/* Normalized & Phonetic Key Trace */}
        {(pair.norm_a || pair.norm_b) && (
          <div>
            <div className="mb-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
              Normalized &amp; Phonetic Key Trace
            </div>
            <div className="space-y-1 border-2 border-[var(--line-soft)] bg-[var(--paper)] px-3 py-2 font-mono text-[11px]">
              <div className="truncate text-[var(--muted)]">
                <span className="font-bold text-[var(--ink)]">S1:</span> {pair.norm_a}
              </div>
              <div className="truncate text-[var(--muted)]">
                <span className="font-bold text-[var(--ink)]">S2:</span> {pair.norm_b}
              </div>
            </div>
          </div>
        )}

        {/* Attribute Diff Table */}
        <div>
          <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.1em]">
            <span className="font-bold text-[var(--muted)]">Attribute Comparison</span>
            <span className="text-[var(--subtle)]">green = exact · amber = variation</span>
          </div>
          {allCols.length === 0 ? (
            <div className="border border-[var(--line-soft)] bg-[var(--surface)] p-3 font-mono text-xs text-[var(--muted)]">
              Original row attributes unavailable.
            </div>
          ) : (
            <div className="overflow-hidden border-2 border-[var(--line-soft)] bg-[var(--surface)]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b-2 border-[var(--line-soft)] bg-[var(--paper)] font-mono text-[10px] font-bold uppercase tracking-[0.08em] text-[var(--muted)]">
                    <th className="px-2.5 py-1.5">Field</th>
                    <th className="px-2.5 py-1.5">Reference (S1)</th>
                    <th className="px-2.5 py-1.5">Candidate (S2/S3)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line-soft)]">
                  {allCols.map((col) => {
                    const valA = recA[col];
                    const valB = recB[col];
                    const nA = valA ? String(valA).trim().toLowerCase() : '';
                    const nB = valB ? String(valB).trim().toLowerCase() : '';
                    const both = nA !== '' && nB !== '';
                    const exact = both && nA === nB;
                    const diff = both && nA !== nB;

                    return (
                      <tr
                        key={col}
                        className={
                          exact ? 'bg-[var(--green-bg)]' : diff ? 'bg-[var(--amber-bg)]' : ''
                        }
                      >
                        <td className="px-2.5 py-1.5 font-mono text-[11px] font-medium text-[var(--ink-2)]">{col}</td>
                        <td className="px-2.5 py-1.5 text-[11px] text-[var(--ink)]">
                          {valA ?? <span className="text-[var(--faint)]">NULL</span>}
                        </td>
                        <td
                          className={`px-2.5 py-1.5 text-[11px] font-semibold ${
                            exact ? 'text-[var(--green)]' : diff ? 'text-[var(--amber)]' : 'text-[var(--faint)]'
                          }`}
                        >
                          {valB ?? <span className="text-[var(--faint)]">NULL</span>}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Similarity Vector (Attest SHAP-style horizontal bars) */}
        <div>
          <div className="mb-2 flex items-center justify-between font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
            <span>Similarity Vector ({featureEntries.length} signals)</span>
          </div>
          <div className="space-y-1.5 border-2 border-[var(--line-soft)] bg-[var(--paper)] p-3">
            {featureEntries.map(([key, val]) => {
              const isNull = val === null || val === undefined || Number.isNaN(val);
              const pct = isNull ? 0 : Math.min(100, Math.max(0, Number(val) * 100));
              const barColor = isNull
                ? 'var(--faint)'
                : pct >= 78
                ? '#15803d'
                : pct >= 45
                ? '#b45309'
                : '#ff3b1f';

              return (
                <div key={key} className="flex items-center gap-2">
                  <span className="w-24 shrink-0 truncate text-right font-mono text-[10px] text-[var(--muted)]">
                    {formatFeatureName(key)}
                  </span>
                  <div className="h-2 flex-1 overflow-hidden border border-[var(--line-soft)] bg-[var(--surface)]">
                    <div
                      className="h-full transition-[width] duration-300"
                      style={{ width: `${pct}%`, backgroundColor: barColor }}
                    />
                  </div>
                  <span className="w-10 shrink-0 text-right font-mono text-[10px] font-bold text-[var(--ink)] tabular-nums">
                    {isNull ? 'N/A' : Number(val).toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

export default function ResultsView({ jobId, hasDatasets, setView, onReset }) {
  const [analytics, setAnalytics] = useState(null);
  const [results, setResults] = useState([]);
  const [totalCount, setTotalCount] = useState(0);
  const [page, setPage] = useState(1);
  const [activeTab, setActiveTab] = useState('all');
  const [reviewMode, setReviewMode] = useState('table');
  const [focusIdx, setFocusIdx] = useState(0);
  const [selectedPairId, setSelectedPairId] = useState(null);
  const [showHistogram, setShowHistogram] = useState(true);
  const [hoveredBin, setHoveredBin] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [missing, setMissing] = useState(false); // job no longer exists on the server
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState(null);

  const toastTimer = useRef(null);
  const reviewing = useRef(false);

  const showToast = useCallback((msg, isError = false) => {
    setToast({ msg, isError });
    clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), 2600);
  }, []);

  useEffect(() => () => clearTimeout(toastTimer.current), []);

  const loadData = useCallback(async (silent = false) => {
    if (!jobId) return;
    if (!silent) setLoading(true);
    try {
      const decisionParam = activeTab === 'all' ? '' : `&decision=${activeTab}`;
      const qParam = debouncedQuery.trim() ? `&q=${encodeURIComponent(debouncedQuery.trim())}` : '';
      const [analyticsRes, resultsRes] = await Promise.all([
        fetch(`/api/jobs/${jobId}/analytics`, { cache: 'no-store' }),
        fetch(`/api/jobs/${jobId}/results?page=${page}&page_size=${PAGE_SIZE}${decisionParam}${qParam}`, { cache: 'no-store' }),
      ]);

      if (analyticsRes.status === 404 || resultsRes.status === 404) {
        setMissing(true); // e.g. a bookmarked #/results/<id> after the server restarted
        setResults([]);
        setTotalCount(0);
        return;
      }
      setMissing(false);
      if (analyticsRes.ok) {
        setAnalytics(await analyticsRes.json());
      }
      if (resultsRes.ok) {
        const headerTotal = Number(resultsRes.headers.get('X-Total-Count'));
        const rows = (await resultsRes.json()) || [];
        setResults(rows);
        setTotalCount(Number.isFinite(headerTotal) && headerTotal >= 0 ? headerTotal : rows.length);
        setSelectedPairId((prev) => (rows.some((r) => r.id === prev) ? prev : rows[0]?.id || null));
      } else if (!silent) {
        const errData = await resultsRes.json().catch(() => ({}));
        showToast(errData.detail || 'Could not load results.', true);
      }
    } catch (err) {
      console.error(err);
      if (!silent) showToast('Network error loading results.', true);
    } finally {
      if (!silent) setLoading(false);
    }
  }, [jobId, activeTab, page, debouncedQuery, showToast]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Search runs on the server (all pages, not just the visible 50 rows); debounce the typing.
  useEffect(() => {
    if (searchQuery === debouncedQuery) return undefined;
    const t = setTimeout(() => {
      setDebouncedQuery(searchQuery);
      setPage(1);
      setFocusIdx(0);
    }, 300);
    return () => clearTimeout(t);
  }, [searchQuery, debouncedQuery]);

  const filteredResults = results;

  const selectedPair = useMemo(
    () => filteredResults.find((r) => r.id === selectedPairId) || filteredResults[0] || null,
    [filteredResults, selectedPairId]
  );

  const handleTabChange = (tab) => {
    setActiveTab(tab);
    setPage(1);
    setFocusIdx(0);
    if (tab !== 'REVIEW') setReviewMode('table');
  };

  const handleExport = async (type = 'all') => {
    try {
      const res = await fetch(`/api/jobs/${jobId}/export?type=${type}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        showToast(err.detail || `Export failed (${res.status}).`, true);
        return;
      }
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement('a');
      a.href = url;
      a.download = `entityres_${type}_${String(jobId).slice(0, 8)}.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error(err);
      showToast('Network error exporting CSV.', true);
    }
  };

  const handleReviewAction = useCallback(
    async (pairId, label) => {
      if (reviewing.current) return; // ignore double presses while a review is in flight
      reviewing.current = true;
      try {
        const res = await fetch(`/api/jobs/${jobId}/reviews?pair_id=${encodeURIComponent(pairId)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showToast(data.detail || `Failed to update pair (${res.status})`, true);
          return;
        }
        if (data.analytics) {
          setAnalytics(data.analytics);
        }
        setResults((prev) => {
          if (activeTab === 'REVIEW' || (activeTab !== 'all' && activeTab !== label)) {
            return prev.filter((r) => r.id !== pairId);
          }
          return prev.map((r) =>
            r.id === pairId
              ? {
                  ...r,
                  model_probability: r.model_probability ?? r.probability,
                  decision: label,
                  human_reviewed: data.human_reviewed ?? label !== 'REVIEW',
                }
              : r
          );
        });
        if (activeTab === 'REVIEW') {
          setTotalCount((c) => Math.max(0, c - 1));
        }
        showToast(`Pair marked ${label}`);
        await loadData(true);
      } catch (err) {
        console.error(err);
        showToast('Network error updating pair.', true);
      } finally {
        reviewing.current = false;
      }
    },
    [jobId, activeTab, loadData, showToast]
  );

  const activeFocusPair = filteredResults[focusIdx] || filteredResults[0];
  useEffect(() => {
    if (activeTab !== 'REVIEW' || reviewMode !== 'focus' || !activeFocusPair) return;

    const onKeyDown = (e) => {
      // Never hijack browser shortcuts (Ctrl/Cmd+R reload, Ctrl/Cmd+A select all, ...) or key repeats.
      if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
      const tag = e.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.target.isContentEditable) return;
      const key = e.key.toLowerCase();
      if (key === 'a') {
        e.preventDefault();
        handleReviewAction(activeFocusPair.id, 'MATCH');
      } else if (key === 'r') {
        e.preventDefault();
        handleReviewAction(activeFocusPair.id, 'NON_MATCH');
      } else if (key === 'n' || e.key === 'ArrowRight') {
        e.preventDefault();
        setFocusIdx((i) => (filteredResults.length ? (i + 1) % filteredResults.length : 0));
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setFocusIdx((i) => (filteredResults.length ? (i - 1 + filteredResults.length) % filteredResults.length : 0));
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, reviewMode, activeFocusPair, filteredResults.length, handleReviewAction]);

  // Keep the triage cursor in range after items are removed from the queue.
  useEffect(() => {
    if (focusIdx > 0 && focusIdx >= filteredResults.length) {
      setFocusIdx(Math.max(0, filteredResults.length - 1));
    }
  }, [filteredResults.length, focusIdx]);

  const tReview = analytics?.t_review ?? 0.35;
  const tMatch = analytics?.t_match ?? 0.78;
  const histogram = analytics?.confidence_histogram || [];
  const maxBinCount = Math.max(1, ...histogram.map((b) => b.count));
  const totalPages = Math.max(1, Math.ceil(totalCount / PAGE_SIZE));
  const totalResolved = Math.max(1, analytics?.total_candidates || 0);
  const matchShare = analytics ? ((analytics.auto_matches / totalResolved) * 100).toFixed(1) : '0.0';

  return (
    <div className="relative z-10 min-h-screen text-[var(--ink)]">
      <TopBar
        currentView="results"
        canMap={hasDatasets}
        hasJob={Boolean(jobId)}
        jobCompleted
        jobId={jobId}
        onNavigate={(target) => setView(target, target === 'results' ? { jobId } : {})}
        onReset={onReset}
      />

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className={`fixed bottom-5 right-5 z-50 border-2 border-[var(--ink)] px-4 py-2 font-mono text-xs font-bold uppercase tracking-[0.08em] shadow-[var(--shadow-hard)] ${
            toast.isError ? 'bg-[var(--red)] text-white' : 'bg-[var(--ink)] text-[var(--paper)]'
          }`}
        >
          {toast.msg}
        </div>
      )}

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        {/* Top Action & Export Strip */}
        <div className="mb-4 flex flex-wrap items-end justify-between gap-3 border-b-2 border-[var(--ink)] pb-4">
          <div>
            <div className="font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
              Step 04 · Audit &amp; Triage
            </div>
            <h1 className="mt-1 text-2xl font-bold tracking-[-0.03em] text-[var(--ink)]">Resolution Results</h1>
            <p className="text-xs text-[var(--muted)]">
              Calibrated candidate pairs · inspect phonetic key traces, attribute diffs, and triage borderline matches.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowHistogram((v) => !v)}
              className="btn-kinetic-outline px-3 py-1.5 text-[11px]"
            >
              <BarChart2 className="h-3.5 w-3.5" />
              <span>Distribution</span>
              {showHistogram ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
            <button
              type="button"
              onClick={() => handleExport('matches')}
              className="inline-flex items-center gap-1.5 border-2 border-[var(--green)] bg-[var(--green-bg)] px-3 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--green)] transition-colors hover:bg-[var(--green)] hover:text-white"
            >
              <Download className="h-3.5 w-3.5" /> Matches CSV
            </button>
            <button
              type="button"
              onClick={() => handleExport('review')}
              className="inline-flex items-center gap-1.5 border-2 border-[var(--amber)] bg-[var(--amber-bg)] px-3 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--amber)] transition-colors hover:bg-[var(--amber)] hover:text-white"
            >
              <Download className="h-3.5 w-3.5" /> Review CSV
            </button>
            <button
              type="button"
              onClick={() => handleExport('all')}
              className="btn-kinetic px-3.5 py-1.5 text-[11px]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export All</span>
            </button>
          </div>
        </div>

        {/* 5-Tile KPI Strip */}
        <div className="mb-4 grid grid-cols-2 divide-y-2 divide-[var(--ink)] border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)] lg:grid-cols-5 lg:divide-x-2 lg:divide-y-0">
          <div className="px-4 py-3.5">
            <div className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">Pairs Scored</div>
            <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-[var(--ink)]">
                {(analytics?.total_blocked ?? analytics?.total_candidates)?.toLocaleString() ?? '—'}
              </span>
              <span className="text-xs text-[var(--muted)]">{analytics?.total_candidates?.toLocaleString() ?? '—'} listed</span>
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">Auto-Matched</div>
            <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-[var(--green)]">
                {analytics?.auto_matches?.toLocaleString() ?? '—'}
              </span>
              <span className="text-xs text-[var(--muted)]">{matchShare}%</span>
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">Review Queue</div>
            <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-2xl font-bold text-[var(--amber)]">
                {analytics?.reviews_needed?.toLocaleString() ?? '—'}
              </span>
              {analytics?.reviewed_count > 0 && (
                <span className="text-xs text-[var(--muted)]">{analytics.reviewed_count} triaged</span>
              )}
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">Blocking Pruned</div>
            <div className="mt-1 font-mono text-2xl font-bold text-[var(--ink)] tabular-nums">
              {analytics?.pruned_pct != null ? `${analytics.pruned_pct}%` : '—'}
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">Runtime</div>
            <div className="mt-1 font-mono text-2xl font-bold text-[var(--hot)] tabular-nums">
              {analytics?.processing_time_s != null ? `${analytics.processing_time_s}s` : '—'}
            </div>
          </div>
        </div>

        {/* Confidence Histogram */}
        {showHistogram && histogram.length > 0 && (
          <div className="mb-4 border-2 border-[var(--ink)] bg-[var(--surface)] px-4 py-3 shadow-[var(--shadow-hard)]">
            <div className="mb-2 flex items-center justify-between font-mono text-[11px]">
              <span className="font-bold uppercase tracking-[0.08em] text-[var(--ink)]">
                Probability Distribution · <span className="text-[var(--muted)]">T_review {Math.round(tReview * 100)}% · T_match {Math.round(tMatch * 100)}%</span>
              </span>
              <span className="text-[var(--muted)] tabular-nums">
                {hoveredBin ? `${hoveredBin.bin}: ${hoveredBin.count.toLocaleString()} pairs` : 'Hover bin to inspect'}
              </span>
            </div>
            <div className="grid h-16 grid-cols-10 items-end gap-1.5">
              {histogram.map((b) => {
                // Empty bins render as a hairline, not as a (misleading) 10% bar.
                const heightStyle = b.count ? `${Math.max(4, Math.round((b.count / maxBinCount) * 100))}%` : '2px';
                const color =
                  b.min >= tMatch - 1e-9 ? 'bg-[#15803d]' : b.min >= tReview - 1e-9 ? 'bg-[#b45309]' : 'bg-[#ff3b1f]';
                return (
                  <div
                    key={b.bin}
                    onMouseEnter={() => setHoveredBin(b)}
                    onMouseLeave={() => setHoveredBin(null)}
                    className="flex h-full cursor-pointer flex-col items-center justify-end gap-1"
                  >
                    <div
                      className={`w-full ${color} opacity-80 transition-opacity duration-150 hover:opacity-100`}
                      style={{ height: heightStyle }}
                    />
                    <span className="font-mono text-[10px] text-[var(--muted)] tabular-nums">
                      {b.bin.replace('%', '')}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Main Split-Pane Workbench */}
        <div className="overflow-hidden border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)]">
          {/* Filter Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-[var(--ink)] bg-[var(--paper)] px-4">
            <div className="flex items-center gap-0" role="tablist" aria-label="Decision filter">
              {[
                { id: 'all', label: 'All Pairs' },
                { id: 'MATCH', label: 'Matches' },
                { id: 'REVIEW', label: 'Review', badge: analytics?.reviews_needed },
                { id: 'NON_MATCH', label: 'Rejected' },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === t.id}
                  onClick={() => handleTabChange(t.id)}
                  className={`flex items-center gap-1.5 border-b-[3px] px-3.5 py-2.5 font-mono text-[11px] font-bold uppercase tracking-[0.08em] transition-colors ${
                    activeTab === t.id
                      ? 'border-[var(--hot)] bg-[var(--surface)] text-[var(--hot)]'
                      : 'border-transparent text-[var(--muted)] hover:bg-[var(--surface)] hover:text-[var(--ink)]'
                  }`}
                >
                  {t.label}
                  {t.badge > 0 && (
                    <span className="border border-[var(--amber-bd)] bg-[var(--amber-bg)] px-1.5 py-0.5 text-[10px] font-bold text-[var(--amber)] tabular-nums">
                      {t.badge}
                    </span>
                  )}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2.5 py-2">
              {activeTab === 'REVIEW' && (
                <div className="inline-flex border-2 border-[var(--ink)] bg-[var(--surface)] p-0.5 font-mono text-[10px] font-bold uppercase">
                  <button
                    type="button"
                    onClick={() => setReviewMode('table')}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 ${
                      reviewMode === 'table' ? 'bg-[var(--ink)] text-[var(--paper)]' : 'text-[var(--muted)]'
                    }`}
                  >
                    <LayoutList className="h-3 w-3" /> Split
                  </button>
                  <button
                    type="button"
                    onClick={() => setReviewMode('focus')}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 ${
                      reviewMode === 'focus' ? 'bg-[var(--hot)] text-[var(--on-hot)]' : 'text-[var(--muted)]'
                    }`}
                  >
                    <Keyboard className="h-3 w-3" /> Triage
                  </button>
                </div>
              )}

              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--muted)]" />
                <label htmlFor="pair-search" className="sr-only">Filter pairs by ID or text</label>
                <input
                  id="pair-search"
                  name="pair-search"
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search ID, name, address..."
                  className="w-52 border-2 border-[var(--line-soft)] bg-[var(--surface)] py-1.5 pl-8 pr-2.5 text-xs text-[var(--ink)] placeholder:text-[var(--faint)] focus:border-[var(--hot)] focus:outline-none"
                />
              </div>

              <div className="flex items-center gap-1.5 font-mono text-xs text-[var(--muted)] tabular-nums">
                <span>
                  {page}/{totalPages} ({totalCount})
                </span>
                <button
                  type="button"
                  aria-label="Previous page"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="border border-[var(--ink)] bg-[var(--surface)] p-1.5 hover:bg-[var(--ink)] hover:text-[var(--paper)] disabled:opacity-30"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  aria-label="Next page"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="border border-[var(--ink)] bg-[var(--surface)] p-1.5 hover:bg-[var(--ink)] hover:text-[var(--paper)] disabled:opacity-30"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          {loading ? (
            <div className="flex h-80 items-center justify-center font-mono text-xs text-[var(--muted)]">
              Loading resolved pairs...
            </div>
          ) : missing ? (
            <div className="flex h-80 flex-col items-center justify-center gap-4 p-6 text-center">
              <div className="font-mono text-xs font-bold uppercase text-[var(--red)]">This run no longer exists</div>
              <p className="max-w-md text-xs text-[var(--muted)]">
                Results are kept in server memory and expire after about an hour or when the server restarts.
                Run the pipeline again to regenerate them.
              </p>
              <button type="button" onClick={() => setView('workspace')} className="btn-kinetic px-4 py-2 text-[11px]">
                <span>Start a new run</span>
              </button>
            </div>
          ) : filteredResults.length === 0 ? (
            <div className="flex h-80 items-center justify-center font-mono text-xs text-[var(--muted)]">
              No records in this view.
            </div>
          ) : activeTab === 'REVIEW' && reviewMode === 'focus' && activeFocusPair ? (
            <div className="p-5">
              <div className="mx-auto max-w-4xl">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-2 border-[var(--ink)] bg-[var(--paper)] px-3.5 py-2 font-mono text-xs">
                  <span className="font-bold text-[var(--ink)] tabular-nums">
                    ITEM {Math.min(focusIdx + 1, filteredResults.length)} OF {filteredResults.length}
                  </span>
                  <div className="flex items-center gap-3 text-[11px] text-[var(--ink-2)]">
                    <span><kbd className="border border-[var(--ink)] bg-[var(--surface)] px-1.5 font-bold text-[var(--green)]">A</kbd> Match</span>
                    <span><kbd className="border border-[var(--ink)] bg-[var(--surface)] px-1.5 font-bold text-[var(--red)]">R</kbd> Reject</span>
                    <span><kbd className="border border-[var(--ink)] bg-[var(--surface)] px-1.5 font-bold text-[var(--ink)]">N / →</kbd> Skip</span>
                  </div>
                </div>

                <div className="overflow-hidden border-2 border-[var(--ink)] bg-[var(--surface)]">
                  <PairInspector pair={activeFocusPair} onReviewAction={handleReviewAction} />
                </div>

                <div className="mt-4 flex items-center justify-center gap-3">
                  <button
                    type="button"
                    onClick={() => handleReviewAction(activeFocusPair.id, 'NON_MATCH')}
                    className="btn-kinetic-outline px-4 py-2 text-[11px]"
                  >
                    <X className="h-3.5 w-3.5 text-[var(--red)]" />
                    <span>Reject (R)</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setFocusIdx((i) => (filteredResults.length ? (i + 1) % filteredResults.length : 0))
                    }
                    className="btn-kinetic-outline px-4 py-2 text-[11px]"
                  >
                    <span>Skip &rarr;</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleReviewAction(activeFocusPair.id, 'MATCH')}
                    className="btn-kinetic px-4 py-2 text-[11px]"
                  >
                    <Check className="h-3.5 w-3.5" />
                    <span>Approve Match (A)</span>
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 divide-y-2 divide-[var(--ink)] lg:grid-cols-12 lg:divide-x-2 lg:divide-y-0">
              <div className="max-h-[640px] overflow-auto lg:col-span-7">
                <table className="w-full border-collapse text-left text-xs">
                  <thead className="sticky top-0 z-10 bg-[var(--paper)]">
                    <tr className="border-b-2 border-[var(--ink)] font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      <th className="px-3.5 py-2.5">Reference (S1)</th>
                      <th className="px-3.5 py-2.5">Candidate (S2/S3)</th>
                      <th className="px-3.5 py-2.5">Confidence</th>
                      <th className="px-3.5 py-2.5">Decision</th>
                      <th className="px-3.5 py-2.5 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--line-soft)]">
                    {filteredResults.map((r) => {
                      const isSelected = selectedPair?.id === r.id;
                      const pct = Math.round(r.probability * 100);
                      return (
                        <tr
                          key={r.id}
                          tabIndex={0}
                          aria-selected={isSelected}
                          onClick={() => setSelectedPairId(r.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setSelectedPairId(r.id);
                            }
                          }}
                          className={`cursor-pointer transition-colors duration-150 ${
                            isSelected
                              ? 'bg-[var(--hot-bg)] shadow-[inset_4px_0_0_0_#ff3b1f]'
                              : 'hover:bg-[var(--paper)]'
                          }`}
                        >
                          <td className="px-3.5 py-2.5">
                            <div className="font-mono text-[11px] font-bold text-[var(--ink)]">{r.record_a_id}</div>
                            {r.record_a_data && (
                              <div className="max-w-[200px] truncate text-[11px] text-[var(--muted)]">
                                {summarizeRecord(r.record_a_data)}
                              </div>
                            )}
                          </td>
                          <td className="px-3.5 py-2.5">
                            <div className="font-mono text-[11px] font-bold text-[var(--ink)]">{r.record_b_id}</div>
                            {r.record_b_data && (
                              <div className="max-w-[200px] truncate text-[11px] text-[var(--muted)]">
                                {summarizeRecord(r.record_b_data)}
                              </div>
                            )}
                          </td>
                          <td className="px-3.5 py-2.5 tabular-nums">
                            <div className="flex items-center gap-2">
                              <div className="h-2 w-12 overflow-hidden border border-[var(--line-soft)] bg-[var(--paper)]">
                                <div
                                  className="h-full"
                                  style={{
                                    width: `${pct}%`,
                                    backgroundColor:
                                      r.decision === 'MATCH'
                                        ? '#15803d'
                                        : r.decision === 'REVIEW'
                                        ? '#b45309'
                                        : '#ff3b1f',
                                  }}
                                />
                              </div>
                              <span className="font-mono text-xs font-bold text-[var(--ink)]">
                                {(r.probability * 100).toFixed(1)}%
                              </span>
                            </div>
                          </td>
                          <td className="px-3.5 py-2.5">
                            <StatusBadge decision={r.decision} />
                          </td>
                          <td
                            className="px-3.5 py-2.5 text-right"
                            onClick={(e) => e.stopPropagation()}
                          >
                            {r.decision === 'REVIEW' ? (
                              <div className="inline-flex items-center gap-1.5">
                                <button
                                  type="button"
                                  title="Approve as Match"
                                  aria-label={`Approve ${r.record_a_id} and ${r.record_b_id} as match`}
                                  onClick={() => handleReviewAction(r.id, 'MATCH')}
                                  className="border border-[var(--green-bd)] bg-[var(--green-bg)] p-1.5 text-[var(--green)] transition-colors hover:bg-[var(--green)] hover:text-white"
                                >
                                  <Check className="h-3.5 w-3.5" />
                                </button>
                                <button
                                  type="button"
                                  title="Reject as Non-Match"
                                  aria-label={`Reject ${r.record_a_id} and ${r.record_b_id} as non-match`}
                                  onClick={() => handleReviewAction(r.id, 'NON_MATCH')}
                                  className="border border-[var(--red-bd)] bg-[var(--red-bg)] p-1.5 text-[var(--red)] transition-colors hover:bg-[var(--red)] hover:text-white"
                                >
                                  <X className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            ) : (
                              <span className="font-mono text-[10px] uppercase text-[var(--faint)]">inspect</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="max-h-[640px] overflow-hidden bg-[var(--surface)] lg:col-span-5">
                <PairInspector pair={selectedPair} onReviewAction={handleReviewAction} />
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
