import { useEffect, useRef } from 'react';

const TARGETS = 'a, button, label, input, select, textarea, [role="button"], [role="tab"], tr[tabindex], .cursor-target';

export default function KineticCursor() {
  const dotRef = useRef(null);
  const ringRef = useRef(null);

  useEffect(() => {
    const finePointer = window.matchMedia('(pointer: fine)').matches;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!finePointer || reducedMotion) return;

    const dot = dotRef.current;
    const ring = ringRef.current;
    let mx = 0;
    let my = 0;
    let rx = 0;
    let ry = 0;
    let rafId = 0;
    let started = false;

    const place = (el, x, y) => {
      el.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%)`;
    };

    const tick = () => {
      rx += (mx - rx) * 0.16;
      ry += (my - ry) * 0.16;
      place(dot, mx, my);
      place(ring, rx, ry);
      // Stop the loop once the ring has caught up; restart on the next mouse move.
      if (Math.abs(mx - rx) < 0.1 && Math.abs(my - ry) < 0.1) {
        rafId = 0;
        return;
      }
      rafId = requestAnimationFrame(tick);
    };

    const onMove = (e) => {
      mx = e.clientX;
      my = e.clientY;
      if (!started) {
        started = true;
        rx = mx;
        ry = my;
        document.body.classList.add('has-kinetic-cursor', 'k-visible');
      }
      if (!rafId) rafId = requestAnimationFrame(tick);
    };

    // One handler decides hover state from the element under the pointer, so it cannot
    // get stuck when a hovered node is removed from the DOM (e.g. a review row).
    const syncHover = (e) => {
      const el = e.target instanceof Element ? e.target : null;
      document.body.classList.toggle('k-hover', Boolean(el && el.closest(TARGETS)));
    };
    const clearHover = () => document.body.classList.remove('k-hover');

    window.addEventListener('mousemove', onMove, { passive: true });
    document.addEventListener('mouseover', syncHover, { passive: true });
    document.addEventListener('pointerdown', clearHover, { passive: true });
    window.addEventListener('scroll', clearHover, { passive: true });
    document.documentElement.addEventListener('mouseleave', clearHover);

    return () => {
      document.body.classList.remove('has-kinetic-cursor', 'k-hover', 'k-visible');
      window.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseover', syncHover);
      document.removeEventListener('pointerdown', clearHover);
      window.removeEventListener('scroll', clearHover);
      document.documentElement.removeEventListener('mouseleave', clearHover);
      cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <>
      <div id="k-cursor-dot" ref={dotRef} aria-hidden="true" />
      <div id="k-cursor-ring" ref={ringRef} aria-hidden="true" />
    </>
  );
}
