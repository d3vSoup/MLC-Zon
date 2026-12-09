import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Sparkles } from 'lucide-react';
import TopBar from './components/TopBar';

const PROBE_EXAMPLES = [
  {
    id: 'indic_bn',
    title: '01 · Indic Bengali Script',
    sub: 'S1-755362802 ↔ S3-440254853 · Kolkata WB',
    a: {
      name: 'Prabhav Business Center',
      address: '797, Lake Town Block A, Kolkata, Howrah, West Bengal',
      country: 'India',
    },
    b: {
      name: 'Mr Prabhav Business Services',
      address: 'Plot 334 797, Lake Town Block A, Kolkata, Howrah, পশ্চিমবঙ্গ',
      country: 'India',
    },
  },
  {
    id: 'indic_hi',
    title: '02 · Devanagari Translit',
    sub: 'S1-719919136 ↔ S2-680886210 · New Delhi',
    a: {
      name: 'Al Blue Consultancy Limited',
      address: '24/7-A, Second Floor Tilak Nagar, New Delhi, West Delhi, Delhi',
      country: 'India',
    },
    b: {
      name: 'अल ब्लू कंसल्टेंसी लिमिटेड',
      address: 'SECOND FLOOR TILAK NAGAR, 24/7-A, NEW DELHI, WEST DELHI, Delhi',
      country: 'India',
    },
  },
  {
    id: 'france',
    title: '03 · France Zero-Shot',
    sub: 'S1-156285671 ↔ S3-871416040 · Bordeaux',
    a: {
      name: '<< Team Ecole',
      address: '175 Boulevard du Président Franklin Roosevelt, Bordeaux, Nouvelle-Aquitaine',
      country: 'France',
    },
    b: {
      name: '<< Team Ecole EURL',
      address: 'N° 175 Boulevard Du President Franklin Roosevelt, Bordeaux, Gironde',
      country: 'France',
    },
  },
  {
    id: 'decoy',
    title: '04 · Same-City Negative',
    sub: 'S1-597762257 ↔ S2-680886210 · New Delhi',
    a: {
      name: 'Green Logistics Private Limited',
      address: 'E-7, Second Floor, New Delhi, South Delhi, Delhi',
      country: 'India',
    },
    b: {
      name: 'अल ब्लू कंसल्टेंसी लिमिटेड',
      address: 'SECOND FLOOR TILAK NAGAR, 24/7-A, NEW DELHI, WEST DELHI, Delhi',
      country: 'India',
    },
  },
];

export default function ProbeView({ canMap, lastJobId, jobCompleted, setView, onReset }) {
  const [recA, setRecA] = useState(PROBE_EXAMPLES[0].a);
  const [recB, setRecB] = useState(PROBE_EXAMPLES[0].b);
  const [activePreset, setActivePreset] = useState('indic_bn');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [stale, setStale] = useState(false);
  const abortRef = useRef(null);

  // Any edit makes the displayed verdict out of date.
  const editA = (patch) => {
    setRecA((r) => ({ ...r, ...patch }));
    setStale(true);
    setActivePreset(null);
  };
  const editB = (patch) => {
    setRecB((r) => ({ ...r, ...patch }));
    setStale(true);
    setActivePreset(null);
  };

  const scorePair = async (a = recA, b = recB) => {
    abortRef.current?.abort(); // drop any in-flight request so answers cannot arrive out of order
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch('/api/resolve-pair', {
        method: 'POST',
        signal: ctrl.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name_a: a.name,
          address_a: a.address,
          country_a: a.country,
          name_b: b.name,
          address_b: b.address,
          country_b: b.country,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        const detail = Array.isArray(err.detail) ? 'Invalid input (check field lengths).' : err.detail;
        throw new Error(detail || `Scoring failed (${res.status}).`);
      }
      setResult(await res.json());
      setStale(false);
    } catch (err) {
      if (err.name === 'AbortError') return;
      console.error(err);
      setError(err.message || 'Network error - could not reach the scoring API.');
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  };

  useEffect(() => {
    scorePair(PROBE_EXAMPLES[0].a, PROBE_EXAMPLES[0].b);
    return () => abortRef.current?.abort();
  }, []);

  const loadPreset = (ex) => {
    setActivePreset(ex.id);
    setStale(false);
    setRecA(ex.a);
    setRecB(ex.b);
    scorePair(ex.a, ex.b);
  };

  const decision = result?.decision || 'PENDING';
  const pillStyle =
    decision === 'MATCH'
      ? 'border-[var(--green-bd)] bg-[var(--green-bg)] text-[var(--green)]'
      : decision === 'REVIEW'
      ? 'border-[var(--amber-bd)] bg-[var(--amber-bg)] text-[var(--amber)]'
      : 'border-[var(--red-bd)] bg-[var(--red-bg)] text-[var(--red)]';

  const featureList = result ? Object.entries(result.features) : [];

  return (
    <div className="relative z-10 min-h-screen text-[var(--ink)]">
      <TopBar
        currentView="probe"
        canMap={canMap}
        hasJob={Boolean(lastJobId)}
        jobCompleted={jobCompleted}
        jobId={lastJobId}
        onNavigate={(target) => setView(target, target === 'results' ? { jobId: lastJobId } : {})}
        onReset={onReset}
      />

      <main className="mx-auto max-w-[1320px] px-4 py-8 sm:px-6">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b-2 border-[var(--ink)] pb-4">
          <div>
            <div className="font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
              Interactive Diagnostic Probe
            </div>
            <h1 className="mt-1 text-2xl font-bold tracking-[-0.03em] text-[var(--ink)] sm:text-3xl">
              Live Pair Resolution Inspector
            </h1>
            <p className="mt-1 text-xs text-[var(--muted)]">
              Test any two business records in real time. Inspect Indic transliteration, phonetic skeletons, and feature contributions.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setView('workspace')}
            className="btn-kinetic-outline px-4 py-2 text-[11px]"
          >
            <span>Open Batch Workbench</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* 4 Quick Example Cards (Attest Quick Grid style) */}
        <div className="mb-6 grid grid-cols-1 border-2 border-[var(--ink)] bg-[var(--surface)] sm:grid-cols-2 lg:grid-cols-4">
          {PROBE_EXAMPLES.map((ex, idx) => {
            const active = activePreset === ex.id;
            return (
              <button
                key={ex.id}
                type="button"
                onClick={() => loadPreset(ex)}
                className={`step-card cursor-pointer border-b-2 border-[var(--ink)] p-4 text-left lg:border-b-0 ${
                  idx < 3 ? 'lg:border-r-2' : ''
                } ${active ? 'bg-[var(--hot-bg)]' : 'bg-[var(--surface)] hover:bg-[var(--paper)]'}`}
              >
                <div className="font-mono text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--ink)]">
                  {ex.title}
                </div>
                <div className="mt-1 text-xs text-[var(--muted)]">{ex.sub}</div>
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left: Editable Pair Inputs */}
          <div className="border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)] lg:col-span-6">
            <div className="flex items-center justify-between border-b-2 border-[var(--ink)] bg-[var(--paper)] px-4 py-2.5">
              <span className="font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--ink)]">
                Input Records
              </span>
              <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-[var(--muted)]">
                POST /api/resolve-pair
              </span>
            </div>

            <div className="space-y-5 p-5">
              {/* Record A */}
              <div className="border-2 border-[var(--line-soft)] bg-[var(--paper)] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <span className="font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-[var(--ink)]">
                    Reference Record (S1)
                  </span>
                  <select
                    aria-label="Reference country"
                    value={recA.country}
                    onChange={(e) => editA({ country: e.target.value })}
                    className="border border-[var(--ink)] bg-[var(--surface)] px-2 py-1 font-mono text-[11px] text-[var(--ink)]"
                  >
                    <option value="India">India</option>
                    <option value="US">US</option>
                    <option value="France">France</option>
                  </select>
                </div>
                <div className="space-y-2.5">
                  <div>
                    <label htmlFor="probe-name-a" className="mb-1 block font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Business Name
                    </label>
                    <input
                      id="probe-name-a"
                      type="text"
                      value={recA.name}
                      onChange={(e) => editA({ name: e.target.value })}
                      className="w-full border-2 border-[var(--line-soft)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--hot)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="probe-addr-a" className="mb-1 block font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Business Address
                    </label>
                    <input
                      id="probe-addr-a"
                      type="text"
                      value={recA.address}
                      onChange={(e) => editA({ address: e.target.value })}
                      className="w-full border-2 border-[var(--line-soft)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--hot)] focus:outline-none"
                    />
                  </div>
                </div>
              </div>

              {/* Record B */}
              <div className="border-2 border-[var(--line-soft)] bg-[var(--paper)] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <span className="font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-[var(--ink)]">
                    Candidate Record (S2 / S3)
                  </span>
                  <select
                    aria-label="Candidate country"
                    value={recB.country}
                    onChange={(e) => editB({ country: e.target.value })}
                    className="border border-[var(--ink)] bg-[var(--surface)] px-2 py-1 font-mono text-[11px] text-[var(--ink)]"
                  >
                    <option value="India">India</option>
                    <option value="US">US</option>
                    <option value="France">France</option>
                  </select>
                </div>
                <div className="space-y-2.5">
                  <div>
                    <label htmlFor="probe-name-b" className="mb-1 block font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Business Name
                    </label>
                    <input
                      id="probe-name-b"
                      type="text"
                      value={recB.name}
                      onChange={(e) => editB({ name: e.target.value })}
                      className="w-full border-2 border-[var(--line-soft)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--hot)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="probe-addr-b" className="mb-1 block font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Business Address
                    </label>
                    <input
                      id="probe-addr-b"
                      type="text"
                      value={recB.address}
                      onChange={(e) => editB({ address: e.target.value })}
                      className="w-full border-2 border-[var(--line-soft)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink)] focus:border-[var(--hot)] focus:outline-none"
                    />
                  </div>
                </div>
              </div>

              <button
                type="button"
                disabled={loading}
                onClick={() => scorePair()}
                className="btn-kinetic w-full py-3 text-xs"
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>{loading ? 'Scoring Pair...' : 'Resolve & Score Pair →'}</span>
              </button>
              {error && (
                <div role="alert" className="border-2 border-[var(--red)] bg-[var(--red-bg)] px-3 py-2 font-mono text-xs text-[var(--red)]">
                  {error}
                </div>
              )}
            </div>
          </div>

          {/* Right: Verdict, Trace, SHAP-style Bars */}
          <div className="border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)] lg:col-span-6">
            <div className="flex items-center justify-between border-b-2 border-[var(--ink)] bg-[var(--paper)] px-4 py-2.5">
              <span className="font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--ink)]">
                Decision &amp; Feature Trace
              </span>
              {result && (
                <span className={`border px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-[0.08em] ${pillStyle}`}>
                  {decision}
                </span>
              )}
            </div>

            {result ? (
              <div className={`space-y-5 p-5 transition-opacity ${stale ? 'opacity-50' : ''}`}>
                {stale && (
                  <div className="border-2 border-[var(--amber-bd)] bg-[var(--amber-bg)] px-3 py-2 font-mono text-[11px] font-bold uppercase text-[var(--amber)]">
                    Inputs changed - press "Resolve &amp; Score Pair" to refresh this verdict.
                  </div>
                )}
                {(result.warnings || []).map((w) => (
                  <div key={w} className="border-2 border-[var(--amber-bd)] bg-[var(--amber-bg)] px-3 py-2 font-mono text-[11px] text-[var(--amber)]">
                    {w}
                  </div>
                ))}
                {/* 2-Cell Decision Grid */}
                <div className="grid grid-cols-2 border-2 border-[var(--ink)] bg-[var(--paper)]">
                  <div className="border-r-2 border-[var(--ink)] p-4">
                    <div
                      className="font-mono text-2xl font-bold uppercase tracking-tight"
                      style={{
                        color:
                          decision === 'MATCH'
                            ? 'var(--green)'
                            : decision === 'REVIEW'
                            ? 'var(--amber)'
                            : 'var(--red)',
                      }}
                    >
                      {decision}
                    </div>
                    <div className="mt-1 font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Bayesian F0.5 Verdict
                    </div>
                  </div>
                  <div className="p-4">
                    <div className="font-mono text-2xl font-bold text-[var(--ink)] tabular-nums">
                      {(result.probability * 100).toFixed(1)}%
                    </div>
                    <div className="mt-1 font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)]">
                      Calibrated Probability
                    </div>
                  </div>
                </div>

                {/* Normalized & Phonetic Key Trace */}
                <div>
                  <div className="mb-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                    Transliterated &amp; Phonetic Skeleton Trace
                  </div>
                  <div className="space-y-1.5 border-2 border-[var(--line-soft)] bg-[var(--paper)] p-3 font-mono text-[11px]">
                    <div className="break-all text-[var(--muted)]">
                      <span className="font-bold text-[var(--ink)]">NORM(S1):</span> {result.norm_a}
                    </div>
                    <div className="break-all text-[var(--muted)]">
                      <span className="font-bold text-[var(--ink)]">NORM(S2):</span> {result.norm_b}
                    </div>
                  </div>
                </div>

                {/* Similarity Vector (Attest SHAP-bar layout) */}
                <div>
                  <div className="mb-2 flex items-center justify-between font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                    <span>Similarity Vector ({featureList.length} signals)</span>
                    <span>Green ≥ 0.78 · Amber ≥ 0.45</span>
                  </div>
                  <div className="space-y-2 border-2 border-[var(--line-soft)] bg-[var(--paper)] p-3.5">
                    {featureList.map(([k, val]) => {
                      const isNull = val === null || val === undefined;
                      const pct = isNull ? 0 : Math.min(100, Math.max(0, Number(val) * 100));
                      const barColor = isNull
                        ? 'var(--faint)'
                        : pct >= 78 ? '#15803d' : pct >= 45 ? '#b45309' : '#ff3b1f';
                      return (
                        <div key={k} className="flex items-center gap-2.5">
                          <div className="w-24 shrink-0 truncate text-right font-mono text-[10px] text-[var(--muted)]">
                            {k.replace(/_/g, ' ')}
                          </div>
                          <div className="h-2 flex-1 overflow-hidden border border-[var(--line-soft)] bg-[var(--surface)]">
                            <div
                              className="h-full transition-[width] duration-500"
                              style={{ width: `${pct}%`, backgroundColor: barColor }}
                            />
                          </div>
                          <div className="w-11 shrink-0 text-right font-mono text-[11px] font-medium text-[var(--ink)] tabular-nums">
                            {isNull ? 'N/A' : Number(val).toFixed(2)}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex h-80 items-center justify-center font-mono text-xs text-[var(--muted)]">
                Score a pair to view trace and similarity vector.
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
