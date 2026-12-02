// Proposal page extras: the clip of the wall showing video plays while it is on screen.
// It stays put if the reader pauses it, or has asked their device for less motion.

const clip = document.getElementById('wall-clip');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

if (clip && !calm && 'IntersectionObserver' in window) {
  let onScreen = false;
  let stoppedByReader = false;
  clip.addEventListener('pause', () => { if (onScreen && !clip.ended) stoppedByReader = true; });
  clip.addEventListener('play', () => { stoppedByReader = false; });
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (onScreen && !stoppedByReader) clip.play().catch(() => {});
    if (!onScreen) clip.pause();
  }, { threshold: 0.5 }).observe(clip);
}
