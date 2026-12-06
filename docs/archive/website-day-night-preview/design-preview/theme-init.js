// Apply the initial theme before CSS paints. A saved choice takes priority.
(() => {
  let saved;
  try { saved = localStorage.getItem('ptb-design-day-night'); } catch { /* Private storage may be unavailable. */ }
  const theme = saved === 'day' || saved === 'night' ? saved : matchMedia('(prefers-color-scheme: dark)').matches ? 'night' : 'day';
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.add('js');
})();
