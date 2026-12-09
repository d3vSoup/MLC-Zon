import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  Check,
  Database,
  FileSpreadsheet,
  Play,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import KineticCursor from './components/KineticCursor';
import MappingView from './MappingView';
import ProbeView from './ProbeView';
import ProgressView from './ProgressView';
import ResultsView from './ResultsView';
import TopBar from './components/TopBar';

const TYPEWRITER_PHRASES = [
  { text: 'accurately linked.', lang: 'EN · Latin' },
  { text: 'सटीक जुड़ाव।', lang: 'HI · देवनागरी' },
  { text: 'précisément lié.', lang: 'FR · Français' },
  { text: 'সঠিক সংযোগ।', lang: 'BN · বাংলা' },
  { text: 'சரியான இணைப்பு.', lang: 'TA · தமிழ்' },
  { text: 'ఖచ్చితమైన లింక్.', lang: 'TE · తెలుగు' },
  { text: 'ನಿಖರ ಜೋಡಣೆ.', lang: 'KN · ಕನ್ನಡ' },
  { text: 'સચોટ જોડાણ.', lang: 'GU · ગુજરાતી' },
  { text: 'കൃത്യമായ ലിങ്ക്.', lang: 'ML · മലയാളം' },
  { text: 'ਸਹੀ ਜੋੜ।', lang: 'PA · ਗੁਰਮੁਖੀ' },
];

function splitGraphemes(str) {
  if (typeof Intl !== 'undefined' && Intl.Segmenter) {
    const seg = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
    return Array.from(seg.segment(str), (s) => s.segment);
  }
  return Array.from(str);
}

const EQ_TERMS = [
  'Indic Transliteration',
  'Dual-Channel Blocking',
  'Calibrated LightGBM',
  'Precision-First Decisions',
];

const MARQUEE_ITEMS = [
  'INDIC TRANSLITERATION',
  'PHONETIC SKELETON HASHING',
  'DUAL-CHANNEL TF-IDF BLOCKING',
  '20 HYBRID SIMILARITY FEATURES',
  'CALIBRATED LIGHTGBM SCORING',
  'PRECISION-WEIGHTED THRESHOLDS',
  'INDIA · US · FRANCE DEMOS',
  'SAME-CITY DECOY REJECTION',
];

const DEMO_PRESETS = [
  {
    id: 'india_translit',
    name: '01_india_translit',
    rows: '100 × 401',
    desc: 'Indian S1/S2/S3 business entities with Bengali/Indic scripts, Plot/HN noise, and landmarks',
  },
  {
    id: 'us_registry',
    name: '02_us_registry',
    rows: '100 × 387',
    desc: 'US business registries with accent typos, DBA suffixes, and state/street expansions',
  },
  {
    id: 'france_zero_shot',
    name: '03_france_zero_shot',
    rows: '100 × 377',
    desc: 'Unseen-country entities in France with SARL/EURL legal forms and BD./N° addresses',
  },
];

// Count columns in the first line of a CSV/TSV, ignoring delimiters inside quotes.
function countHeaderColumns(line) {
  let best = 0;
  for (const d of [',', ';', '\t', '|']) {
    let inQuotes = false;
    let n = 1;
    for (const ch of line) {
      if (ch === '"') inQuotes = !inQuotes;
      else if (ch === d && !inQuotes) n += 1;
    }
    if (n > best) best = n;
  }
  return line.trim() ? best : 0;
}

// --- tiny hash router so refresh / Back / Forward behave like a real app ---
function viewToHash(name, params = {}) {
  if (name === 'landing') return '';
  if ((name === 'progress' || name === 'results') && params.jobId) return `#/${name}/${params.jobId}`;
  return `#/${name}`;
}

function hashToView(hash) {
  const m = /^#\/(workspace|mapping|probe|progress|results)(?:\/([\w-]+))?$/.exec(hash || '');
  if (!m) return null;
  const [, name, jobId] = m;
  if ((name === 'progress' || name === 'results') && !jobId) return { name: 'workspace', params: {} };
  return { name, params: jobId ? { jobId } : {} };
}

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function CsvUploadPanel({ id, label, sideLabel, file, meta, onFileSelected, onClear }) {
  const [dragging, setDragging] = useState(false);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const f = e.dataTransfer?.files?.[0];
        if (f) onFileSelected(f);
      }}
      className={`border-2 bg-[var(--surface)] p-5 shadow-[var(--shadow-hard)] transition-colors duration-150 ${
        dragging ? 'border-[var(--hot)]' : 'border-[var(--ink)]'
      }`}
    >
      <div className="mb-3 flex items-center justify-between">
        <div>
          <div className="font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-[var(--hot)]">{sideLabel}</div>
          <h3 className="mt-0.5 text-sm font-bold text-[var(--ink)]">{label}</h3>
        </div>
        {file && (
          <button
            type="button"
            onClick={onClear}
            className="border border-[var(--ink)] p-1 text-[var(--ink)] hover:bg-[var(--hot)] hover:text-white"
            title="Clear file"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      <input
        type="file"
        id={id}
        accept=".csv,.tsv"
        className="hidden"
        onChange={(e) => e.target.files?.[0] && onFileSelected(e.target.files[0])}
      />

      <label
        htmlFor={id}
        className={`flex cursor-pointer items-center justify-between border-2 border-dashed px-4 py-5 transition-colors duration-150 ${
          file
            ? 'border-[var(--green)] bg-[var(--green-bg)]'
            : 'border-[var(--line-soft)] bg-[var(--paper)] hover:border-[var(--ink)]'
        }`}
      >
        {file ? (
          <div className="flex min-w-0 items-center gap-3">
            <FileSpreadsheet className="h-5 w-5 shrink-0 text-[var(--green)]" />
            <div className="min-w-0">
              <div className="truncate font-mono text-xs font-bold text-[var(--ink)]">{file.name}</div>
              <div className="font-mono text-[11px] text-[var(--muted)] tabular-nums">
                {formatBytes(file.size)}
                {meta?.cols ? ` · ${meta.cols} columns` : ''}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex items-center gap-3">
            <Upload className="h-4 w-4 text-[var(--muted)]" />
            <div>
              <div className="text-xs font-semibold text-[var(--ink)]">Drop CSV/TSV file or click to browse</div>
              <div className="font-mono text-[10px] text-[var(--muted)]">UTF-8 / Latin-1 · auto delimiter sniffing</div>
            </div>
          </div>
        )}
        <span className="shrink-0 border border-[var(--ink)] bg-[var(--surface)] px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-[0.08em] text-[var(--ink)]">
          {file ? 'Replace' : 'Select'}
        </span>
      </label>
    </div>
  );
}

function HeroTypewriter() {
  const [twText, setTwText] = useState(TYPEWRITER_PHRASES[0].text);
  const [twLang, setTwLang] = useState(TYPEWRITER_PHRASES[0].lang);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    let pi = 0;
    let clusters = splitGraphemes(TYPEWRITER_PHRASES[0].text);
    let ci = clusters.length;
    let del = true;
    let timeoutId;

    const tick = () => {
      if (del) {
        ci -= 1;
        setTwText(clusters.slice(0, ci).join(''));
        if (ci === 0) {
          del = false;
          pi = (pi + 1) % TYPEWRITER_PHRASES.length;
          clusters = splitGraphemes(TYPEWRITER_PHRASES[pi].text);
          setTwLang(TYPEWRITER_PHRASES[pi].lang);
          timeoutId = setTimeout(tick, 380);
          return;
        }
        timeoutId = setTimeout(tick, 38);
      } else {
        ci += 1;
        setTwText(clusters.slice(0, ci).join(''));
        if (ci >= clusters.length) {
          del = true;
          timeoutId = setTimeout(tick, 2100);
          return;
        }
        timeoutId = setTimeout(tick, 68);
      }
    };

    timeoutId = setTimeout(tick, 1800);
    return () => clearTimeout(timeoutId);
  }, []);

  return (
    <span className="mt-1 flex flex-wrap items-baseline gap-4">
      <span className="min-h-[1.12em] whitespace-nowrap text-[clamp(2.2rem,5.4vw,5.4rem)] text-[var(--hot)]">
        {twText || '\u00A0'}
      </span>
      <span className="border-2 border-[var(--ink)] bg-[var(--surface)] px-2.5 py-1 font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-[var(--ink)] align-middle">
        {twLang}
      </span>
    </span>
  );
}

function EquationBar() {
  const [eqIdx, setEqIdx] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setEqIdx((i) => (i + 1) % EQ_TERMS.length), 1500);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="border-y-2 border-[var(--ink)] bg-[var(--surface)]">
      <div className="mx-auto flex h-13 max-w-[1400px] items-center overflow-x-auto px-4 sm:px-6">
        <span className="mr-4 shrink-0 border-r-2 border-[var(--line-soft)] pr-4 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--hot)]">
          EntityRes Score
        </span>
        <span className="px-2 font-mono text-xs text-[var(--faint)]">=</span>
        {EQ_TERMS.map((term, i) => (
          <div key={term} className="flex h-full shrink-0 items-center">
            <span
              className={`flex h-full items-center border-r-2 border-[var(--line-soft)] px-4 font-mono text-[11px] uppercase tracking-[0.1em] transition-colors duration-300 ${
                eqIdx === i
                  ? 'bg-[var(--sunk)] font-bold text-[var(--ink)]'
                  : 'font-medium text-[var(--muted)]'
              }`}
            >
              {term}
            </span>
            {i < EQ_TERMS.length - 1 && (
              <span className="px-2 font-mono text-xs text-[var(--faint)]">+</span>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

function LandingView({ onOpenWorkspace, onOpenProbe, onQuickRun, busyPreset }) {
  const progressRef = useRef(null);
  const [slow, setSlow] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    let raf = 0;
    const update = () => {
      raf = 0;
      const s = document.documentElement.scrollTop;
      const h = document.documentElement.scrollHeight - window.innerHeight;
      if (progressRef.current) progressRef.current.style.transform = `scaleX(${h > 0 ? s / h : 0})`;
    };
    // Write straight to the DOM (no React state) so scrolling never re-renders the landing page.
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      cancelAnimationFrame(raf);
    };
  }, []);

  // Free-tier hosts sleep; tell the visitor why the first click is slow.
  useEffect(() => {
    if (!busyPreset) {
      setSlow(false);
      return undefined;
    }
    const t = setTimeout(() => setSlow(true), 5000);
    return () => clearTimeout(t);
  }, [busyPreset]);

  return (
    <div className="relative z-10 min-h-screen text-[var(--ink)]">
      {/* Sticky Kinetic Nav */}
      <header className="sticky top-0 z-40 border-b-2 border-[var(--ink)] bg-[var(--paper)]/90 backdrop-blur-md">
        <div
          ref={progressRef}
          className="absolute bottom-[-2px] left-0 h-[2px] w-full origin-left bg-[var(--hot)]"
          style={{ transform: 'scaleX(0)' }}
        />
        <div className="mx-auto flex h-14 max-w-[1400px] items-center justify-between px-4 sm:px-6">
          <a
            href="#top"
            className="flex items-center gap-2.5 font-mono text-sm font-bold uppercase tracking-[0.15em] text-[var(--ink)] no-underline hover:text-[var(--hot)]"
          >
            <span className="inline-block h-2.5 w-2.5 bg-[var(--hot)]" />
            EntityRes
          </a>

          <nav className="hidden items-center gap-8 font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--muted)] md:flex">
            <a href="#how" className="nav-link-kinetic hover:text-[var(--ink)]">How it works</a>
            <a href="#proof" className="nav-link-kinetic hover:text-[var(--ink)]">Benchmarks</a>
            <a href="#case-study" className="nav-link-kinetic hover:text-[var(--ink)]">Case study</a>
            <button
              type="button"
              onClick={onOpenProbe}
              className="nav-link-kinetic cursor-pointer uppercase hover:text-[var(--hot)]"
            >
              Live Probe
            </button>
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              aria-label="Menu"
              aria-expanded={menuOpen}
              onClick={() => setMenuOpen((v) => !v)}
              className="border-2 border-[var(--ink)] bg-[var(--surface)] px-2.5 py-2 font-mono text-[11px] font-bold uppercase md:hidden"
            >
              {menuOpen ? 'Close' : 'Menu'}
            </button>
            <button
              type="button"
              onClick={onOpenWorkspace}
              className="btn-kinetic px-4 py-2 text-[11px]"
            >
              <span>Open Workbench</span>
              <span>&rarr;</span>
            </button>
          </div>
        </div>
        {menuOpen && (
          <nav
            aria-label="Sections"
            className="flex flex-col border-t-2 border-[var(--ink)] bg-[var(--surface)] font-mono text-[12px] font-bold uppercase tracking-[0.1em] md:hidden"
          >
            {[
              ['#how', 'How it works'],
              ['#proof', 'Benchmarks'],
              ['#case-study', 'Case study'],
            ].map(([href, label]) => (
              <a
                key={href}
                href={href}
                onClick={() => setMenuOpen(false)}
                className="border-b border-[var(--line-soft)] px-4 py-3 text-[var(--ink)] no-underline"
              >
                {label}
              </a>
            ))}
            <button
              type="button"
              onClick={onOpenProbe}
              className="px-4 py-3 text-left text-[var(--hot)]"
            >
              Live Probe
            </button>
          </nav>
        )}
      </header>

      {/* Hero Section */}
      <section id="top" className="scroll-mt-16 mx-auto max-w-[1400px] px-4 pb-16 pt-14 sm:px-6 lg:pb-20 lg:pt-20">
        <div className="mb-8 inline-flex items-center gap-2.5 border-2 border-[var(--ink)] bg-[var(--surface)] px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--ink)]">
          <span className="h-2 w-2 bg-[#15803d]" />
          Multilingual Record Linkage · Dual-Channel Blocking · Precision-First
        </div>

        <h1 className="text-5xl font-bold leading-[0.98] tracking-[-0.04em] text-[var(--ink)] sm:text-7xl lg:text-[5.8rem]">
          <span className="block">Every business</span>
          <span className="block">record</span>
          <HeroTypewriter />
        </h1>

        <div className="mt-12 grid grid-cols-1 items-end gap-10 lg:grid-cols-2 lg:gap-14">
          <p className="max-w-[48ch] text-base leading-relaxed text-[var(--muted)]">
            EntityRes normalizes Indic and Latin scripts into phonetic skeletons, prunes billions of pairs via dual-channel TF-IDF blocking, scores 20 string, address and house-number signals with a calibrated LightGBM model, and sorts every candidate into match, review or reject with precision-first thresholds.
          </p>

          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              disabled={Boolean(busyPreset)}
              onClick={() => onQuickRun('india_translit')}
              className="btn-kinetic px-6 py-3.5 text-xs"
            >
              <Play className="h-3.5 w-3.5" />
              <span>{busyPreset === 'india_translit' ? 'Running Demo...' : 'Run Instant Demo'}</span>
              <span>&rarr;</span>
            </button>

            <button
              type="button"
              onClick={onOpenWorkspace}
              className="btn-kinetic-outline px-6 py-3.5 text-xs"
            >
              <span>Open Workbench</span>
            </button>

            <button
              type="button"
              onClick={onOpenProbe}
              className="btn-kinetic-outline px-5 py-3.5 text-xs"
            >
              <Sparkles className="h-3.5 w-3.5 text-[var(--hot)]" />
              <span>Live Probe</span>
            </button>
            {slow && (
              <p role="status" className="basis-full font-mono text-[11px] text-[var(--amber)]">
                Waking the server - the free tier can take ~30 s on the first request.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Kinetic Equation Bar */}
      <EquationBar />

      {/* Hot Marquee Strip */}
      <div className="marquee-wrap overflow-hidden border-b-2 border-[var(--ink)] bg-[var(--hot)] py-3">
        <div className="marquee-track">
          {[...MARQUEE_ITEMS, ...MARQUEE_ITEMS].map((item, idx) => (
            <span
              key={idx}
              className="inline-flex items-center gap-5 px-8 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--on-hot)]"
            >
              {item}
              <span className="opacity-50">&#10022;</span>
            </span>
          ))}
        </div>
      </div>

      {/* How It Works (4-Column Bordered Steps Grid) */}
      <section id="how" className="scroll-mt-16 border-b-2 border-[var(--ink)] px-4 py-20 sm:px-6">
        <div className="mx-auto max-w-[1400px]">
          <div className="mb-12 flex items-center gap-4 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--muted)]">
            <span>How it works</span>
            <span className="h-[2px] flex-1 bg-[var(--line-soft)]" />
          </div>

          <div className="grid grid-cols-1 border-2 border-[var(--ink)] bg-[var(--surface)] sm:grid-cols-2 lg:grid-cols-4">
            {[
              [
                '01',
                'Normalize & Transliterate',
                'Folds Unicode accents, transliterates Indic Brahmic scripts into Latin phonetics, builds sound-alike consonant skeletons, and canonicalizes legal suffixes.',
              ],
              [
                '02',
                'Dual-Channel Blocking',
                'Combines full-word n-gram TF-IDF (fw) and split half-name / half-address cosine indices (hh) within country, pruning the vast majority of useless comparisons.',
              ],
              [
                '03',
                'Hybrid Feature Scoring',
                'Extracts 20 RapidFuzz, Jaro-Winkler, Monge-Elkan, phonetic-skeleton, address and house-number features and scores each candidate with a calibrated LightGBM model.',
              ],
              [
                '04',
                'Precision-First Decisions',
                'Applies Platt calibration and fixed thresholds (match at 78%, review at 35%) tuned to favour precision, and keeps the top rejected decoy per reference record so you can audit it.',
              ],
            ].map(([num, title, body], idx) => (
              <div
                key={num}
                className={`step-card border-b-2 border-[var(--ink)] p-8 hover:bg-[var(--sunk)] lg:border-b-0 ${
                  idx < 3 ? 'lg:border-r-2' : ''
                }`}
              >
                <div className="mb-6 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--faint)]">
                  {num}
                </div>
                <h2 className="mb-3 text-lg font-bold tracking-[-0.02em] text-[var(--ink)]">{title}</h2>
                <p className="text-sm leading-relaxed text-[var(--muted)]">{body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Split Proof / Benchmarks Section */}
      <section id="proof" className="scroll-mt-16 border-b-2 border-[var(--ink)] bg-[var(--surface)]">
        <div className="mx-auto max-w-[1400px] divide-y-2 divide-[var(--line-soft)]">
          {/* Proof Row 1 */}
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="border-b-2 border-[var(--line-soft)] p-10 lg:border-b-0 lg:border-r-2 lg:p-16">
              <div className="mb-4 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
                Precision-First Metric
              </div>
              <h2 className="mb-4 text-3xl font-bold tracking-[-0.025em] text-[var(--ink)]">
                Built to avoid false merges in noisy corporate registries.
              </h2>
              <p className="max-w-[44ch] text-sm leading-relaxed text-[var(--muted)]">
                In master data management, merging two separate companies causes catastrophic data corruption. The research pipeline optimizes Macro F0.5—weighting precision 4× higher than recall—with isotonic calibration and Bayesian decoding; this demo app uses a Platt-calibrated LightGBM with fixed thresholds.
              </p>
            </div>
            <div className="group flex flex-col justify-center bg-[var(--paper)] p-10 lg:p-16">
              <div className="text-6xl font-bold tracking-[-0.04em] text-[var(--ink)] transition-colors group-hover:text-[var(--hot)] tabular-nums sm:text-7xl">
                99.09%
              </div>
              <div className="mt-3 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                Research pipeline · Out-of-Fold Macro F0.5 · 0.99093
              </div>
            </div>
          </div>

          {/* Proof Row 2 */}
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="group order-2 flex flex-col justify-center border-t-2 border-[var(--line-soft)] bg-[var(--paper)] p-10 lg:order-1 lg:border-r-2 lg:border-t-0 lg:p-16">
              <div className="text-6xl font-bold tracking-[-0.04em] text-[var(--ink)] transition-colors group-hover:text-[var(--hot)] tabular-nums sm:text-7xl">
                98.25%
              </div>
              <div className="mt-3 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                Research pipeline · Blocking Pair Completeness · &gt;99.9% Pruned
              </div>
            </div>
            <div className="order-1 p-10 lg:order-2 lg:p-16">
              <div className="mb-4 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
                Sub-Second Blocking Funnel
              </div>
              <h2 className="mb-4 text-3xl font-bold tracking-[-0.025em] text-[var(--ink)]">
                Billions of pairs collapsed to top-K candidates.
              </h2>
              <p className="max-w-[44ch] text-sm leading-relaxed text-[var(--muted)]">
                In the research pipeline, comparing 2.2M reference records against 10.3M noisy entries naively requires 22 trillion comparisons. Dual-channel sparse TF-IDF blocking retains 98.25% of true matches while cutting candidates by over 99.9%.
              </p>
            </div>
          </div>

          {/* Proof Row 3 */}
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="border-b-2 border-[var(--line-soft)] p-10 lg:border-b-0 lg:border-r-2 lg:p-16">
              <div className="mb-4 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
                Zero-Shot Generalization
              </div>
              <h2 className="mb-4 text-3xl font-bold tracking-[-0.025em] text-[var(--ink)]">
                Cross-border accuracy on completely unseen countries.
              </h2>
              <p className="max-w-[44ch] text-sm leading-relaxed text-[var(--muted)]">
                In the research pipeline, models trained solely on India and US records generalize zero-shot to French registries (SARL, EURL, BD., CEDEX, accented tokens) using multilingual XLM-RoBERTa encoders and unsupervised odds recalibration.
              </p>
            </div>
            <div className="group flex flex-col justify-center bg-[var(--paper)] p-10 lg:p-16">
              <div className="text-6xl font-bold tracking-[-0.04em] text-[var(--ink)] transition-colors group-hover:text-[var(--hot)] tabular-nums sm:text-7xl">
                98.68%
              </div>
              <div className="mt-3 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-[var(--muted)]">
                Research pipeline · Held-Out Score · Includes Unseen France
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Dark Case Study Section (Attest signature #0a0a0a block) */}
      <section
        id="case-study"
        className="scroll-mt-16 relative overflow-hidden border-b-2 border-[var(--ink)] bg-[var(--ink)] px-4 py-24 text-[var(--paper)] sm:px-6"
        style={{
          backgroundImage: 'radial-gradient(circle, rgba(241,241,238,0.08) 1px, transparent 1px)',
          backgroundSize: '28px 28px',
        }}
      >
        <div className="mx-auto grid max-w-[1400px] grid-cols-1 gap-14 lg:grid-cols-2 lg:items-start">
          <div>
            <div className="mb-6 font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
              Case Walkthrough — Cross-Script India Entity
            </div>
            <blockquote className="text-2xl font-semibold leading-snug tracking-[-0.02em] text-[var(--paper)] sm:text-3xl">
              &ldquo;Al Blue Consultancy Limited in New Delhi vs. अल ब्लू कंसल्टेंसी लिमिटेड — transliterated from Devanagari into Latin phonetics, skeleton-hashed, and matched by LightGBM while rejecting same-city Second Floor non-matches.&rdquo;
            </blockquote>
            <div className="mt-8 font-mono text-[11px] uppercase tracking-[0.1em] text-[var(--faint)]">
              Indic Brahmic Transliteration · House-Number Verification · Decoy Rejection
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <div className="border-2 border-white/15 bg-white/5 p-7 transition-colors hover:border-white/35 hover:bg-white/10">
              <div className="text-3xl font-bold text-[var(--paper)] tabular-nums">153.46M</div>
              <div className="mt-2 text-xs text-white/60">
                Research pipeline: candidate pairs scored across 5-fold cross-validation in 10.4 GB peak memory
              </div>
            </div>
            <div className="border-2 border-white/15 bg-white/5 p-7 transition-colors hover:border-white/35 hover:bg-white/10">
              <div className="text-3xl font-bold text-[var(--paper)] tabular-nums">4&times; Precision Weight</div>
              <div className="mt-2 text-xs text-white/60">
                F0.5 tuning weights precision four times as heavily as recall when choosing decisions
              </div>
            </div>
            <div className="border-2 border-white/15 bg-white/5 p-7 transition-colors hover:border-white/35 hover:bg-white/10">
              <div className="text-3xl font-bold text-[var(--paper)] tabular-nums">3 Scripts · 0 LLMs</div>
              <div className="mt-2 text-xs text-white/60">
                Handles India, US, and France records with no external LLM or third-party API calls
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Bottom CTA */}
      <section className="border-b-2 border-[var(--ink)] bg-[var(--surface)] px-4 py-24 text-center sm:px-6">
        <div className="mx-auto max-w-xl">
          <h2 className="text-4xl font-bold leading-tight tracking-[-0.03em] text-[var(--ink)] sm:text-5xl">
            Run the pipeline live.<br />
            <span className="text-[var(--hot)]">Inspect every decision.</span>
          </h2>
          <p className="mx-auto mt-5 max-w-[42ch] text-sm leading-relaxed text-[var(--muted)]">
            Launch an end-to-end run on benchmark India, US, or France records—or type custom messy names in Live Probe.
          </p>
          <div className="mt-9 flex flex-wrap items-center justify-center gap-4">
            <button
              type="button"
              disabled={Boolean(busyPreset)}
              onClick={() => onQuickRun('india_translit')}
              className="btn-kinetic px-7 py-3.5 text-xs"
            >
              <span>Run Instant Demo</span>
              <span>&rarr;</span>
            </button>
            <button
              type="button"
              onClick={onOpenProbe}
              className="btn-kinetic-outline px-7 py-3.5 text-xs"
            >
              <span>Open Live Probe</span>
            </button>
          </div>
        </div>
      </section>

      <footer className="flex flex-wrap items-center justify-between gap-2 bg-[var(--paper)] px-4 py-5 sm:px-6">
        <span className="font-mono text-xs font-bold uppercase tracking-[0.13em] text-[var(--ink)]">EntityRes</span>
        <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-[var(--muted)]">
          Multilingual Business Entity Resolution Workbench
        </span>
      </footer>
    </div>
  );
}

function App() {
  const [viewState, setViewState] = useState(() => {
    const initial = hashToView(window.location.hash);
    // Mapping needs in-memory datasets that do not survive a reload.
    if (!initial || initial.name === 'mapping') return { name: initial ? 'workspace' : 'landing', params: {} };
    return initial;
  });
  const [fileA, setFileA] = useState(null);
  const [fileB, setFileB] = useState(null);
  const [metaA, setMetaA] = useState(null);
  const [metaB, setMetaB] = useState(null);
  const [datasetA, setDatasetA] = useState(null);
  const [datasetB, setDatasetB] = useState(null);
  const [lastJobId, setLastJobId] = useState(() => hashToView(window.location.hash)?.params?.jobId ?? null);
  const [jobCompleted, setJobCompleted] = useState(() => hashToView(window.location.hash)?.name === 'results');
  const [uploading, setUploading] = useState(false);
  const [loadingPreset, setLoadingPreset] = useState(null);
  const [uploadError, setUploadError] = useState(null);

  // Stable identity: child effects (e.g. job polling) list setView as a dependency.
  const setView = useCallback((name, params = {}) => {
    if (params.jobId) {
      setLastJobId(params.jobId);
      setJobCompleted(name === 'results');
    } else if (name === 'results') {
      setJobCompleted(true);
    }
    setViewState({ name, params });
    const target = viewToHash(name, params);
    if (window.location.hash !== target) {
      const url = target || window.location.pathname + window.location.search;
      // progress -> results replaces the entry; otherwise Back would land on a finished
      // progress screen that immediately redirects forward again (a back-button trap).
      if (name === 'results' && window.location.hash.startsWith('#/progress/')) {
        window.history.replaceState(null, '', url);
      } else {
        window.history.pushState(null, '', url);
      }
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, []);

  // Back / Forward: restore the view named in the URL.
  useEffect(() => {
    const onPop = () => {
      const next = hashToView(window.location.hash);
      if (!next) {
        // plain anchors on the landing page (#how, #proof...) keep the current view
        if (!window.location.hash) setViewState({ name: 'landing', params: {} });
        return;
      }
      if (next.name === 'mapping') {
        setViewState((cur) => (cur.name === 'mapping' ? cur : { name: 'workspace', params: {} }));
        return;
      }
      if (next.params.jobId) {
        setLastJobId(next.params.jobId);
        setJobCompleted(next.name === 'results');
      }
      setViewState(next);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const resetWorkspace = () => {
    setFileA(null);
    setFileB(null);
    setMetaA(null);
    setMetaB(null);
    setDatasetA(null);
    setDatasetB(null);
    setLastJobId(null);
    setJobCompleted(false);
    setUploadError(null);
    setView('workspace');
  };

  const sniffHeaders = (file, setter) => {
    const reader = new FileReader();
    reader.onload = (ev) => {
      const text = String(ev.target?.result || '');
      const firstLine = text.split(/\r?\n/)[0] || '';
      setter({ cols: countHeaderColumns(firstLine) });
    };
    reader.readAsText(file.slice(0, 4096));
  };

  const handleUpload = async () => {
    if (!fileA || !fileB) return;
    setUploading(true);
    setUploadError(null);
    try {
      const uploadFile = async (file) => {
        const formData = new FormData();
        formData.append('file', file);
        const res = await fetch('/api/datasets', { method: 'POST', body: formData });
        if (!res.ok) {
          const errorData = await res.json().catch(() => ({}));
          throw new Error(errorData.detail || `Failed to upload ${file.name}`);
        }
        return await res.json();
      };

      const [resA, resB] = await Promise.all([uploadFile(fileA), uploadFile(fileB)]);
      setDatasetA(resA);
      setDatasetB(resB);
      setLastJobId(null);
      setJobCompleted(false);
      setView('mapping');
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleLoadDemo = async (presetId) => {
    setLoadingPreset(presetId);
    setUploadError(null);
    try {
      const res = await fetch(`/api/datasets/demo/${presetId}`, { method: 'POST' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to load demo preset');
      }
      const data = await res.json();
      setDatasetA(data.dataset_a);
      setDatasetB(data.dataset_b);
      setLastJobId(null);
      setJobCompleted(false);
      setView('mapping');
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setLoadingPreset(null);
    }
  };

  const handleQuickRun = async (presetId) => {
    setLoadingPreset(presetId);
    setUploadError(null);
    try {
      const res = await fetch(`/api/datasets/demo/${presetId}/quick-run`, { method: 'POST' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to quick-run preset');
      }
      const data = await res.json();
      setDatasetA(data.dataset_a);
      setDatasetB(data.dataset_b);
      setJobCompleted(false);
      setView('progress', { jobId: data.job.id });
    } catch (err) {
      setUploadError(err.message);
      setView('workspace');
    } finally {
      setLoadingPreset(null);
    }
  };

  const view = viewState.name;

  return (
    <>
      <KineticCursor />
      {view === 'landing' && (
        <LandingView
          onOpenWorkspace={() => setView('workspace')}
          onOpenProbe={() => setView('probe')}
          onQuickRun={handleQuickRun}
          busyPreset={loadingPreset}
        />
      )}

      {view === 'probe' && (
        <ProbeView
          canMap={Boolean(datasetA && datasetB)}
          lastJobId={lastJobId}
          jobCompleted={jobCompleted}
          setView={setView}
          onReset={resetWorkspace}
        />
      )}

      {view === 'workspace' && (
        <div className="relative z-10 min-h-screen text-[var(--ink)]">
          <TopBar
            currentView="workspace"
            canMap={Boolean(datasetA && datasetB)}
            hasJob={Boolean(lastJobId)}
            jobCompleted={jobCompleted}
            jobId={lastJobId}
            onNavigate={(target) => setView(target, target === 'results' ? { jobId: lastJobId } : {})}
            onReset={resetWorkspace}
          />

          <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
            <div className="mb-6 flex flex-col justify-between gap-2 border-b-2 border-[var(--ink)] pb-5 sm:flex-row sm:items-end">
              <div>
                <div className="font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">
                  Step 01 · Source Ingestion
                </div>
                <h1 className="mt-1 text-2xl font-bold tracking-[-0.03em] text-[var(--ink)]">Dataset Ingestion</h1>
                <p className="mt-1 text-xs text-[var(--muted)]">
                  Mount two CSV or TSV files to profile schemas and detect delimiters, or run one of the curated multilingual datasets below.
                </p>
              </div>
              <span className="font-mono text-[11px] uppercase text-[var(--muted)]">CSV / TSV · UTF-8 / Latin-1</span>
            </div>

            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <CsvUploadPanel
                id="file-a"
                sideLabel="Reference Source (S1)"
                label="Authoritative / Master Registry"
                file={fileA}
                meta={metaA}
                onFileSelected={(f) => {
                  setFileA(f);
                  sniffHeaders(f, setMetaA);
                }}
                onClear={() => {
                  setFileA(null);
                  setMetaA(null);
                }}
              />
              <CsvUploadPanel
                id="file-b"
                sideLabel="Candidate Source (S2 / S3)"
                label="Secondary / Noisy Feed"
                file={fileB}
                meta={metaB}
                onFileSelected={(f) => {
                  setFileB(f);
                  sniffHeaders(f, setMetaB);
                }}
                onClear={() => {
                  setFileB(null);
                  setMetaB(null);
                }}
              />
            </div>

            {uploadError && (
              <div className="mt-4 border-2 border-[var(--red)] bg-[var(--red-bg)] px-4 py-2.5 font-mono text-xs text-[var(--red)]">
                {uploadError}
              </div>
            )}

            <div className="mt-5 flex items-center justify-between">
              <span className="font-mono text-xs text-[var(--muted)]">
                {fileA && fileB ? 'Ready to upload and profile.' : 'Select both files or launch a preset dataset below.'}
              </span>
              <button
                type="button"
                disabled={!fileA || !fileB || uploading}
                onClick={handleUpload}
                className="btn-kinetic px-4 py-2 text-[11px]"
              >
                <span>{uploading ? 'Uploading & Profiling...' : 'Continue to Schema Mapping'}</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Benchmark Presets Table */}
            <div className="mt-10 overflow-hidden border-2 border-[var(--ink)] bg-[var(--surface)] shadow-[var(--shadow-hard)]">
              <div className="flex items-center justify-between border-b-2 border-[var(--ink)] bg-[var(--paper)] px-4 py-3">
                <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase tracking-[0.1em] text-[var(--ink)]">
                  <Database className="h-3.5 w-3.5 text-[var(--hot)]" />
                  Curated Multilingual Datasets
                </div>
                <span className="font-mono text-[10px] uppercase text-[var(--muted)]">Real S1 ↔ S2/S3 Slices</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <tbody className="divide-y divide-[var(--line-soft)]">
                    {DEMO_PRESETS.map((preset) => {
                      const busy = loadingPreset === preset.id;
                      return (
                        <tr key={preset.id} className="hover:bg-[var(--paper)]/70">
                          <td className="px-4 py-3.5 font-mono text-xs font-bold text-[var(--ink)]">{preset.name}</td>
                          <td className="px-4 py-3.5 font-mono text-[11px] text-[var(--muted)] tabular-nums">{preset.rows}</td>
                          <td className="hidden px-4 py-3.5 text-xs text-[var(--muted)] sm:table-cell">{preset.desc}</td>
                          <td className="px-4 py-3.5 text-right">
                            <div className="inline-flex items-center gap-2">
                              <button
                                type="button"
                                disabled={Boolean(loadingPreset)}
                                onClick={() => handleLoadDemo(preset.id)}
                                className="btn-kinetic-outline px-3 py-1.5 text-[10px]"
                              >
                                <Check className="h-3 w-3 text-[var(--green)]" />
                                <span>{busy ? 'Loading...' : 'Map Schema'}</span>
                              </button>
                              <button
                                type="button"
                                disabled={Boolean(loadingPreset)}
                                onClick={() => handleQuickRun(preset.id)}
                                className="btn-kinetic px-3 py-1.5 text-[10px]"
                              >
                                <Play className="h-3 w-3" />
                                <span>Quick Run</span>
                              </button>
                            </div>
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
      )}

      {view === 'mapping' && (
        <MappingView
          datasetA={datasetA}
          datasetB={datasetB}
          lastJobId={lastJobId}
          jobCompleted={jobCompleted}
          setView={setView}
          onReset={resetWorkspace}
        />
      )}

      {view === 'progress' && (
        <ProgressView
          jobId={viewState.params.jobId}
          canMap={Boolean(datasetA && datasetB)}
          setView={setView}
          onReset={resetWorkspace}
        />
      )}

      {view === 'results' && (
        <ResultsView
          jobId={viewState.params.jobId}
          hasDatasets={Boolean(datasetA && datasetB)}
          setView={setView}
          onReset={resetWorkspace}
        />
      )}
    </>
  );
}

export default App;
