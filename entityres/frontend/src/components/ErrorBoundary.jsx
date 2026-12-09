import { Component } from 'react';

export default class ErrorBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error('EntityRes UI crashed:', error, info?.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="relative z-10 mx-auto max-w-xl px-6 py-24 text-[var(--ink)]">
        <div className="border-2 border-[var(--ink)] bg-[var(--surface)] p-6 shadow-[var(--shadow-hard)]">
          <div className="font-mono text-[11px] font-bold uppercase tracking-[0.13em] text-[var(--hot)]">Something broke</div>
          <h1 className="mt-1 text-xl font-bold">The workbench hit an unexpected error.</h1>
          <pre className="mt-3 max-h-40 overflow-auto border-2 border-[var(--line-soft)] bg-[var(--paper)] p-3 font-mono text-xs">
            {String(this.state.error?.message || this.state.error)}
          </pre>
          <button type="button" onClick={() => window.location.reload()} className="btn-kinetic mt-4 px-4 py-2 text-[11px]">
            <span>Reload</span>
          </button>
        </div>
      </div>
    );
  }
}
