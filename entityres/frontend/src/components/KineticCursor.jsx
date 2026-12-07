import { useEffect, useRef } from 'react';

export default function KineticCursor() {
  const dotRef = useRef(null);
  const ringRef = useRef(null);

  useEffect(() => {
    const finePointer = window.matchMedia('(pointer: fine)').matches;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!finePointer || reducedMotion) return;

    document.body.classList.add('has-kinetic-cursor');

    let mx = window.innerWidth / 2;
    let my = window.innerHeight / 2;
    let rx = mx;
    let ry = my;
    let rafId = 0;

    const onMove = (e) => {
      mx = e.clientX;
      my = e.clientY;
    };

    const onOver = (e) => {
      if (e.target.closest('a, button, label, input, select, [role="button"], .cursor-target')) {
        document.body.classList.add('k-hover');
      }
    };

    const onOut = (e) => {
      if (e.target.closest('a, button, label, input, select, [role="button"], .cursor-target')) {
        document.body.classList.remove('k-hover');
      }
    };

    const tick = () => {
      if (dotRef.current && ringRef.current) {
        dotRef.current.style.left = `${mx}px`;
        dotRef.current.style.top = `${my}px`;
        rx += (mx - rx) * 0.16;
        ry += (my - ry) * 0.16;
        ringRef.current.style.left = `${rx}px`;
        ringRef.current.style.top = `${ry}px`;
      }
      rafId = requestAnimationFrame(tick);
    };

    window.addEventListener('mousemove', onMove, { passive: true });
    document.addEventListener('mouseover', onOver, { passive: true });
    document.addEventListener('mouseout', onOut, { passive: true });
    rafId = requestAnimationFrame(tick);

    return () => {
      document.body.classList.remove('has-kinetic-cursor', 'k-hover');
      window.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseover', onOver);
      document.removeEventListener('mouseout', onOut);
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
