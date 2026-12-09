import { useEffect, useState } from 'react';
import { Check, Circle, Loader2, XCircle } from 'lucide-react';
import TopBar from './components/TopBar';

const STAGES = [
  { id: 'initializing', label: '01 · Ingest & index source tables', threshold: 8 },
  { id: 'normalizing', label: '02 · Transliterate Indic scripts & build sound-alike skeletons', threshold: 25 },
  { id: 'blocking', label: '03 · Dual-channel TF-IDF candidate blocking (fw + hh)', threshold: 48 },
  { id: 'features', label: '04 · Compute RapidFuzz string, address & house-number vector', threshold: 70 },
  { id: 'decoding', label: '05 · Calibrated scoring & Expected-F0.5 decoding', threshold: 92 },
];

export default function ProgressView({ jobId, canMap, setView, onReset }) {
  const [job, setJob] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [waking, setWaking] = useState(false);

  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setElapsed((Date.now() - start) / 1000), 100);
    return () => clearInterval(timer);
  }, [jobId]);

  useEffect(() => {
    if (!jobId) return;

    let active = true;
    let interval; // declared before poll() so the first (immediate) poll can safely clear it
    const startedAt = Date.now();
    const poll = async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`, { cache: 'no-store' });
        if (!active) return;
        if (res.status === 404) {
          clearInterval(interval);
          setJob({
            status: 'FAILED',
            progress: 0,
            error: 'Job not found - the server was restarted or the job expired. Please run it again.',
          });
          return;
        }
        if (!res.ok) return;
        setWaking(false);
        const data = await res.json();
        setJob(data);
        if (data.status === 'COMPLETED') {
          clearInterval(interval);
          setTimeout(() => {
            if (active) setView('results', { jobId });
          }, 300);
        } else if (data.status === 'FAILED') {
          clearInterval(interval);
        }
      } catch (err) {
        console.error(err);
        if (Date.now() - startedAt > 6000) setWaking(true);
      }
    };

    interval = setInterval(poll, 350);
    poll();
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [jobId, setView]);

  const rawProgress = job?.progress || 0;
  const progress = rawProgress > 0 && rawProgress <= 1 ? rawProgress * 100 : rawProgress;

  return (
    <div className="relative z-10 min-h-screen text-[var(--ink)]">
      <TopBar
        currentView="progress"
        canMap={canMap}
        hasJob={Boolean(jobId)}
        jobCompleted={job?.status === 'COMPLETED'}
        jobId={jobId}
        onNavigate={(target) => setView(target, target === 'results' ? { jobId } : {})}
        onReset={onReset}
      />

      <main className="mx-auto flex max-w-2xl flex-col px-4 py-16 sm:px-6">
        <div className="border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard-lg)]">
          <div className="flex items-center justify-between border-b-2 border-[var(--ink)] bg-[var(--paper)] px-5 py-3.5">
            <div>
              <div className="font-mono text-xs font-bold uppercase tracking-[0.12em] text-[var(--ink)]">
                EntityRes Pipeline Execution
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[var(--muted)]">{jobId}</div>
            </div>
            <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
              <span className="font-bold text-[var(--ink)]">{elapsed.toFixed(1)}s</span>
              <span
                className={`border px-2 py-0.5 text-[10px] font-bold uppercase tracking-[0.08em] ${
                  job?.status === 'FAILED'
                    ? 'border-[var(--red-bd)] bg-[var(--red-bg)] text-[var(--red)]'
                    : job?.status === 'COMPLETED'
                    ? 'border-[var(--green-bd)] bg-[var(--green-bg)] text-[var(--green)]'
                    : 'border-[var(--ink)] bg-[var(--surface)] text-[var(--ink)]'
                }`}
              >
                {job?.status || 'PENDING'}
              </span>
            </div>
          </div>

          <div className="h-3 w-full border-b-2 border-[var(--ink)] bg-[var(--paper)]">
            <div
              className={`h-full transition-[width] duration-300 ease-out ${
                job?.status === 'FAILED' ? 'bg-[var(--red)]' : 'bg-[var(--hot)]'
              }`}
              style={{ width: `${Math.min(100, progress)}%` }}
            />
          </div>

          {job?.status === 'FAILED' ? (
            <div className="p-5">
              <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase text-[var(--red)]">
                <XCircle className="h-4 w-4" /> Job Failed
              </div>
              <pre className="mt-3 max-h-48 overflow-auto border-2 border-[var(--line-soft)] bg-[var(--paper)] p-3 font-mono text-xs text-[var(--ink-2)]">
                {job.error || 'Unknown error occurred.'}
              </pre>
              <button
                type="button"
                onClick={() => setView('workspace')}
                className="btn-kinetic-outline mt-4 px-3 py-1.5 text-[11px]"
              >
                <span>Return to Ingestion</span>
              </button>
            </div>
          ) : (
            <div className="divide-y divide-[var(--line-soft)]">
              {waking && !job && (
                <div className="px-5 py-3 font-mono text-[11px] text-[var(--amber)]">
                  Waking the server - the free tier can take ~30 s on the first request...
                </div>
              )}
              {STAGES.map((stage, idx) => {
                // Drive the checklist from the stage the backend actually reports.
                const currentIdx = STAGES.findIndex((s) => s.id === job?.stage);
                const done = job?.status === 'COMPLETED' || (currentIdx >= 0 && idx < currentIdx);
                const active = !done && currentIdx === idx;
                return (
                  <div key={stage.id} className="flex items-center justify-between px-5 py-3.5 text-xs">
                    <div className="flex items-center gap-3">
                      {done ? (
                        <Check className="h-4 w-4 text-[var(--green)]" />
                      ) : active ? (
                        <Loader2 className="h-4 w-4 animate-spin text-[var(--hot)]" />
                      ) : (
                        <Circle className="h-4 w-4 text-[var(--faint)]" />
                      )}
                      <span className={done || active ? 'font-semibold text-[var(--ink)]' : 'text-[var(--muted)]'}>
                        {stage.label}
                      </span>
                    </div>
                    <span className="font-mono text-[10px] font-bold uppercase tracking-[0.1em] text-[var(--muted)] tabular-nums">
                      {done ? 'DONE' : active ? 'RUNNING' : 'QUEUED'}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
