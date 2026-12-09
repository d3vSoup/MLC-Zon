import { useCallback, useEffect, useState } from 'react';
import {
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Eye,
  Trash2,
  Wand2,
} from 'lucide-react';
import TopBar from './components/TopBar';

const CANONICAL_FIELDS = [
  { id: 'business_name', label: 'business_name', hint: 'Legal or DBA company name' },
  { id: 'business_address', label: 'business_address', hint: 'Street, house number & landmarks' },
  { id: 'country', label: 'country', hint: 'Within-country blocking gate' },
  { id: 'city', label: 'city', hint: 'City / district / suburb' },
  { id: 'postcode', label: 'postcode', hint: '5 or 6-digit PIN / ZIP code' },
  { id: 'phone', label: 'phone', hint: 'Optional contact number' },
];

function guessColumns(columns) {
  const guesses = {
    business_name: [],
    business_address: [],
    country: [],
    city: [],
    postcode: [],
    phone: [],
  };
  columns.forEach((col) => {
    const c = col.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (c.includes('name') || (c.includes('business') && !c.includes('address')) || c.includes('company') || c.includes('org')) {
      guesses.business_name.push(col);
    } else if (c.includes('address') || c.includes('street') || c.includes('addr')) {
      guesses.business_address.push(col);
    } else if (c.includes('country')) {
      guesses.country.push(col);
    } else if (c.includes('city') || c.includes('suburb') || c.includes('town')) {
      guesses.city.push(col);
    } else if (c.includes('post') || c.includes('zip') || c.includes('pin')) {
      guesses.postcode.push(col);
    } else if (c.includes('phone') || c.includes('mobile')) {
      guesses.phone.push(col);
    }
  });
  return guesses;
}

function sampleConcat(sampleRow, selectedCols) {
  if (!sampleRow || !selectedCols?.length) return null;
  const parts = selectedCols
    .map((c) => sampleRow[c])
    .filter((v) => v !== null && v !== undefined && String(v).trim() !== '');
  return parts.length ? parts.join(' ') : null;
}

function DatasetSummaryCell({ label, dataset, preview }) {
  const [open, setOpen] = useState(false);
  const cols = Object.keys(dataset?.profile_data?.dtypes || {});
  const missingMap = dataset?.profile_data?.missing_pct || {};
  const avgMissing = cols.length
    ? Object.values(missingMap).reduce((a, b) => a + Number(b || 0), 0) / cols.length
    : 0;
  const rows = preview?.rows || dataset?.profile_data?.samples || [];
  const previewCols = preview?.columns || cols;

  return (
    <div className="p-4">
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--hot)]">{label}</span>
            <span className="truncate font-mono text-xs font-semibold text-[var(--ink)]">{dataset?.filename}</span>
          </div>
          <div className="mt-1 flex items-center gap-3 font-mono text-[11px] text-[var(--muted)] tabular-nums">
            <span>{dataset?.row_count?.toLocaleString() ?? 0} rows</span>
            <span>·</span>
            <span>{dataset?.profile_data?.cols ?? cols.length} cols</span>
            <span>·</span>
            <span>{(100 - avgMissing).toFixed(1)}% non-null</span>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="inline-flex shrink-0 items-center gap-1.5 border border-[var(--ink)] bg-[var(--paper)] px-2.5 py-1 font-mono text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--ink)] transition-colors hover:bg-[var(--ink)] hover:text-[var(--paper)]"
        >
          <Eye className="h-3 w-3" /> Preview {open ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
        </button>
      </div>

      {open && rows.length > 0 && (
        <div className="mt-3 overflow-x-auto border-2 border-[var(--line-soft)] bg-[var(--paper)]">
          <table className="w-full text-left font-mono text-[11px]">
            <thead>
              <tr className="border-b-2 border-[var(--line-soft)] bg-[var(--sunk)] text-[var(--ink-2)]">
                {previewCols.map((c) => (
                  <th key={c} className="whitespace-nowrap px-2.5 py-1.5 font-bold">
                    {c}{' '}
                    {missingMap[c] > 0 && (
                      <span className="text-[var(--amber)]">({missingMap[c]}%)</span>
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--line-soft)]">
              {rows.slice(0, 5).map((r, idx) => (
                <tr key={idx} className="text-[var(--ink)]">
                  {previewCols.map((c) => (
                    <td key={c} className="max-w-[180px] truncate whitespace-nowrap px-2.5 py-1.5">
                      {r[c] ?? <span className="text-[var(--faint)]">NULL</span>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default function MappingView({ datasetA, datasetB, lastJobId, jobCompleted, setView, onReset }) {
  const [mapping, setMapping] = useState({});
  const [starting, setStarting] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [previewA, setPreviewA] = useState(null);
  const [previewB, setPreviewB] = useState(null);

  useEffect(() => {
    if (!datasetA?.id || !datasetB?.id) return;
    Promise.all([
      fetch(`/api/datasets/${datasetA.id}/preview?n=5`).then((r) => (r.ok ? r.json() : null)),
      fetch(`/api/datasets/${datasetB.id}/preview?n=5`).then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([pA, pB]) => {
        if (pA) setPreviewA(pA);
        if (pB) setPreviewB(pB);
      })
      .catch((err) => console.error('Preview fetch error:', err));
  }, [datasetA?.id, datasetB?.id]);

  const runAutoMap = useCallback(() => {
    const colsA = Object.keys(datasetA?.profile_data?.dtypes || {});
    const colsB = Object.keys(datasetB?.profile_data?.dtypes || {});
    const gA = guessColumns(colsA);
    const gB = guessColumns(colsB);
    const next = {};
    CANONICAL_FIELDS.forEach((f) => {
      next[f.id] = { a: gA[f.id] || [], b: gB[f.id] || [] };
    });
    setMapping(next);
  }, [datasetA, datasetB]);

  useEffect(() => {
    runAutoMap();
  }, [runAutoMap]);

  const clearMapping = () => {
    const empty = {};
    CANONICAL_FIELDS.forEach((f) => {
      empty[f.id] = { a: [], b: [] };
    });
    setMapping(empty);
  };

  const toggleColumn = (fieldId, side, colName) => {
    setMapping((prev) => {
      const curr = prev[fieldId]?.[side] || [];
      const updated = curr.includes(colName) ? curr.filter((c) => c !== colName) : [...curr, colName];
      return {
        ...prev,
        [fieldId]: {
          ...prev[fieldId],
          [side]: updated,
        },
      };
    });
  };

  const handleStartJob = async () => {
    setStarting(true);
    setErrorMsg(null);
    const cleanMapping = {};
    Object.keys(mapping).forEach((key) => {
      const { a, b } = mapping[key];
      if (a.length > 0 || b.length > 0) {
        cleanMapping[key] = { a, b };
      }
    });

    try {
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_a_id: datasetA.id,
          dataset_b_id: datasetB.id,
          mapping_config: cleanMapping,
          model_id: 'lgbm2_ce_calibrated',
        }),
      });
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to start job');
      }
      const job = await res.json();
      setView('progress', { jobId: job.id });
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setStarting(false);
    }
  };

  const colsA = Object.keys(datasetA?.profile_data?.dtypes || {});
  const colsB = Object.keys(datasetB?.profile_data?.dtypes || {});
  const sampleA = (previewA?.rows || datasetA?.profile_data?.samples || [])[0];
  const sampleB = (previewB?.rows || datasetB?.profile_data?.samples || [])[0];
  const linkedCount = CANONICAL_FIELDS.filter(
    (f) => (mapping[f.id]?.a?.length || 0) > 0 && (mapping[f.id]?.b?.length || 0) > 0
  ).length;

  return (
    <div className="relative z-10 min-h-screen text-[var(--ink)]">
      <TopBar
        currentView="mapping"
        canMap
        hasJob={Boolean(lastJobId)}
        jobCompleted={jobCompleted}
        jobId={lastJobId}
        onNavigate={(target) => setView(target, target === 'results' ? { jobId: lastJobId } : {})}
        onReset={onReset}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 border-b-2 border-[var(--ink)] pb-4">
          <div>
            <div className="font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
              Step 02 · Schema Alignment
            </div>
            <h1 className="mt-1 text-2xl font-bold tracking-[-0.03em] text-[var(--ink)]">Schema Mapping</h1>
            <p className="mt-0.5 text-xs text-[var(--muted)]">
              Stitch source columns into canonical EntityRes fields before running multilingual normalization and blocking.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="border-2 border-[var(--ink)] bg-[var(--surface)] px-2.5 py-1.5 font-mono text-[11px] font-bold text-[var(--ink)] tabular-nums">
              {linkedCount}/{CANONICAL_FIELDS.length} LINKED
            </span>
            <button
              type="button"
              onClick={runAutoMap}
              className="btn-kinetic-outline px-3 py-1.5 text-[11px]"
            >
              <Wand2 className="h-3.5 w-3.5 text-[var(--hot)]" />
              <span>Auto-map</span>
            </button>
            <button
              type="button"
              onClick={clearMapping}
              className="btn-kinetic-outline px-3 py-1.5 text-[11px]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Clear</span>
            </button>
            <button
              type="button"
              disabled={starting || linkedCount === 0}
              onClick={handleStartJob}
              className="btn-kinetic px-4 py-1.5 text-[11px]"
            >
              <span>{starting ? 'Starting...' : 'Run Resolution Job'}</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="mb-5 grid grid-cols-1 divide-y-2 divide-[var(--ink)] border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)] lg:grid-cols-2 lg:divide-x-2 lg:divide-y-0">
          <DatasetSummaryCell label="Reference (S1)" dataset={datasetA} preview={previewA} />
          <DatasetSummaryCell label="Candidate (S2/S3)" dataset={datasetB} preview={previewB} />
        </div>

        {errorMsg && (
          <div className="mb-4 border-2 border-[var(--red)] bg-[var(--red-bg)] px-4 py-2.5 font-mono text-xs text-[var(--red)]">
            {errorMsg}
          </div>
        )}

        <div className="overflow-hidden border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)]">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b-2 border-[var(--ink)] bg-[var(--paper)] font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                  <th className="w-48 px-4 py-3">Canonical Field</th>
                  <th className="px-4 py-3">Reference (S1) Columns</th>
                  <th className="px-4 py-3">Candidate (S2/S3) Columns</th>
                  <th className="w-64 px-4 py-3">Row 1 Concat Preview</th>
                  <th className="w-28 px-4 py-3 text-right">State</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line-soft)]">
                {CANONICAL_FIELDS.map((field) => {
                  const selA = mapping[field.id]?.a || [];
                  const selB = mapping[field.id]?.b || [];
                  const linked = selA.length > 0 && selB.length > 0;
                  const single = (selA.length > 0) !== (selB.length > 0);
                  const liveA = sampleConcat(sampleA, selA);
                  const liveB = sampleConcat(sampleB, selB);

                  return (
                    <tr key={field.id} className="hover:bg-[var(--paper)]/70">
                      <td className="px-4 py-3 align-top">
                        <div className="font-mono text-xs font-bold text-[var(--ink)]">{field.label}</div>
                        <div className="mt-0.5 text-[11px] text-[var(--muted)]">{field.hint}</div>
                      </td>
                      <td className="px-4 py-3 align-top">
                        <div className="flex flex-wrap gap-1.5">
                          {colsA.map((col) => {
                            const active = selA.includes(col);
                            const order = selA.indexOf(col);
                            return (
                              <button
                                key={col}
                                type="button"
                                onClick={() => toggleColumn(field.id, 'a', col)}
                                className={`inline-flex items-center gap-1.5 border px-2 py-1 font-mono text-[11px] transition-colors ${
                                  active
                                    ? 'border-[var(--ink)] bg-[var(--ink)] font-bold text-[var(--paper)]'
                                    : 'border-[var(--line-soft)] bg-[var(--surface)] text-[var(--ink-2)] hover:border-[var(--ink)]'
                                }`}
                              >
                                {active && (
                                  <span className="bg-[var(--hot)] px-1 text-[10px] font-bold text-[var(--on-hot)] tabular-nums">
                                    {order + 1}
                                  </span>
                                )}
                                {col}
                              </button>
                            );
                          })}
                        </div>
                      </td>
                      <td className="px-4 py-3 align-top">
                        <div className="flex flex-wrap gap-1.5">
                          {colsB.map((col) => {
                            const active = selB.includes(col);
                            const order = selB.indexOf(col);
                            return (
                              <button
                                key={col}
                                type="button"
                                onClick={() => toggleColumn(field.id, 'b', col)}
                                className={`inline-flex items-center gap-1.5 border px-2 py-1 font-mono text-[11px] transition-colors ${
                                  active
                                    ? 'border-[var(--ink)] bg-[var(--ink)] font-bold text-[var(--paper)]'
                                    : 'border-[var(--line-soft)] bg-[var(--surface)] text-[var(--ink-2)] hover:border-[var(--ink)]'
                                }`}
                              >
                                {active && (
                                  <span className="bg-[var(--hot)] px-1 text-[10px] font-bold text-[var(--on-hot)] tabular-nums">
                                    {order + 1}
                                  </span>
                                )}
                                {col}
                              </button>
                            );
                          })}
                        </div>
                      </td>
                      <td className="px-4 py-3 align-top font-mono text-[11px]">
                        {liveA || liveB ? (
                          <div className="space-y-1">
                            <div className="truncate text-[var(--ink)]">
                              <span className="text-[var(--muted)]">S1: </span>
                              {liveA ?? '—'}
                            </div>
                            <div className="truncate text-[var(--ink-2)]">
                              <span className="text-[var(--muted)]">S2: </span>
                              {liveB ?? '—'}
                            </div>
                          </div>
                        ) : (
                          <span className="text-[var(--faint)]">Unmapped</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right align-top">
                        {linked ? (
                          <span className="inline-flex items-center gap-1.5 border border-[var(--green-bd)] bg-[var(--green-bg)] px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-[0.06em] text-[var(--green)]">
                            <span className="h-1.5 w-1.5 bg-[#22C55E]" />
                            Linked
                          </span>
                        ) : single ? (
                          <span className="inline-flex items-center gap-1.5 border border-[var(--amber-bd)] bg-[var(--amber-bg)] px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-[0.06em] text-[var(--amber)]">
                            Partial
                          </span>
                        ) : (
                          <span className="font-mono text-[10px] uppercase text-[var(--faint)]">Skipped</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </main>
    </div>
  );
}
