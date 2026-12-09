import { useEffect, useState } from 'react';
import { RotateCcw, Sparkles } from 'lucide-react';

const STEPS = [
  { id: 'workspace', num: '01', label: 'Ingest' },
  { id: 'mapping', num: '02', label: 'Schema' },
  { id: 'progress', num: '03', label: 'Pipeline' },
  { id: 'results', num: '04', label: 'Results' },
];

export default function TopBar({
  currentView,
  canMap = false,
  hasJob = false,
  jobCompleted = false,
  jobId = null,
  onNavigate,
  onReset,
}) {
  const isEnabled = (stepId) => {
    if (stepId === 'workspace') return true;
    if (stepId === 'mapping') return canMap;
    if (stepId === 'progress') return hasJob && !jobCompleted;
    if (stepId === 'results') return hasJob && jobCompleted;
    return false;
  };

  // Real health check instead of a decorative "online" badge.
  const [api, setApi] = useState('checking');
  useEffect(() => {
    let alive = true;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 45000);
    fetch('/api/health', { cache: 'no-store', signal: ctrl.signal })
      .then((r) => alive && setApi(r.ok ? 'up' : 'down'))
      .catch(() => alive && setApi('down'))
      .finally(() => clearTimeout(timer));
    return () => {
      alive = false;
      ctrl.abort();
      clearTimeout(timer);
    };
  }, []);
  const apiStyle =
    api === 'up'
      ? 'border-[var(--green-bd)] bg-[var(--green-bg)] text-[var(--green)]'
      : api === 'down'
      ? 'border-[var(--red-bd)] bg-[var(--red-bg)] text-[var(--red)]'
      : 'border-[var(--line-soft)] bg-[var(--paper)] text-[var(--muted)]';
  const apiDot = api === 'up' ? 'bg-[#22C55E]' : api === 'down' ? 'bg-[#EF4444]' : 'bg-[var(--faint)]';
  const apiLabel =
    api === 'up' ? 'Model API online' : api === 'down' ? 'Model API offline' : 'Waking model API...';

  return (
    <>
    <header className="sticky top-0 z-40 h-14 border-b-2 border-[var(--ink)] bg-[var(--surface)]/95 backdrop-blur-md">
      <div className="mx-auto flex h-full max-w-[1440px] items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-4">
          <button
            type="button"
            onClick={() => onNavigate('landing')}
            className="flex items-center gap-2.5 text-left font-mono text-sm font-bold uppercase tracking-[0.15em] text-[var(--ink)] transition-colors hover:text-[var(--hot)]"
          >
            <span className="inline-block h-2.5 w-2.5 bg-[var(--hot)]" />
            EntityRes
          </button>

          <span className="hidden font-mono text-xs text-[var(--faint)] sm:inline">/</span>

          <nav aria-label="Pipeline Steps" className="hidden items-center gap-1 sm:flex">
            {STEPS.map((step) => {
              const active = step.id === currentView;
              const enabled = isEnabled(step.id);
              return (
                <button
                  key={step.id}
                  type="button"
                  disabled={!enabled}
                  onClick={() => enabled && onNavigate(step.id)}
                  className={`flex items-center gap-1.5 border-b-2 px-3 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.1em] transition-colors ${
                    active
                      ? 'border-[var(--hot)] bg-[var(--hot-bg)] text-[var(--hot)]'
                      : enabled
                      ? 'border-transparent text-[var(--muted)] hover:bg-[var(--paper)] hover:text-[var(--ink)]'
                      : 'cursor-not-allowed border-transparent text-[var(--faint)]/60'
                  }`}
                >
                  <span>{step.num}</span>
                  <span>{step.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2.5">
          {jobId && (
            <span className="hidden border border-[var(--line-soft)] bg-[var(--paper)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink-2)] tabular-nums md:inline">
              JOB:{jobId.slice(0, 8)}
            </span>
          )}
          <span
            role="status"
            className={`hidden items-center gap-1.5 border px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-[0.08em] lg:inline-flex ${apiStyle}`}
          >
            <span className={`h-1.5 w-1.5 ${apiDot}`} />
            {apiLabel}
          </span>
          <button
            type="button"
            onClick={() => onNavigate('probe')}
            className={`inline-flex items-center gap-1.5 border-2 border-[var(--ink)] px-3 py-1 font-mono text-[11px] font-bold uppercase tracking-[0.1em] transition-colors ${
              currentView === 'probe'
                ? 'bg-[var(--hot)] text-[var(--on-hot)]'
                : 'bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--paper)]'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Live Probe
          </button>
          {onReset && (
            <button
              type="button"
              onClick={onReset}
              className="btn-kinetic-outline px-3 py-1 text-[11px]"
            >
              <RotateCcw className="h-3 w-3" />
              <span>New Run</span>
            </button>
          )}
        </div>
      </div>
    </header>
    {/* Step navigation for narrow screens (the header copy is hidden below sm) */}
    <nav aria-label="Pipeline Steps (compact)" className="relative z-30 flex border-b-2 border-[var(--ink)] bg-[var(--surface)] sm:hidden">
      {STEPS.map((step) => {
        const active = step.id === currentView;
        const enabled = isEnabled(step.id);
        return (
          <button
            key={step.id}
            type="button"
            disabled={!enabled}
            aria-current={active ? 'step' : undefined}
            onClick={() => enabled && onNavigate(step.id)}
            className={`flex-1 border-b-2 py-2 font-mono text-[10px] font-bold uppercase tracking-[0.08em] ${
              active
                ? 'border-[var(--hot)] bg-[var(--hot-bg)] text-[var(--hot)]'
                : enabled
                ? 'border-transparent text-[var(--ink)]'
                : 'border-transparent text-[var(--faint)]/60'
            }`}
          >
            {step.num} {step.label}
          </button>
        );
      })}
    </nav>
    </>
  );
}
