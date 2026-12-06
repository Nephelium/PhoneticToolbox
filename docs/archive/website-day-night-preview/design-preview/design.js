(() => {
  'use strict';
  const root = document.documentElement;
  const themeButton = document.querySelector('.theme-toggle');
  const systemTheme = matchMedia('(prefers-color-scheme: dark)');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let explicitTheme = false;
  try { explicitTheme = ['day', 'night'].includes(localStorage.getItem('ptb-design-day-night')); } catch {}
  function setTheme(theme, save = false) {
    root.dataset.theme = theme;
    themeButton.setAttribute('aria-pressed', String(theme === 'night'));
    themeButton.setAttribute('aria-label', theme === 'night' ? '切换到日间模式' : '切换到夜间模式');
    if (save) {
      explicitTheme = true;
      try { localStorage.setItem('ptb-design-day-night', theme); } catch {}
    }
  }
  themeButton.addEventListener('click', () => setTheme(root.dataset.theme === 'day' ? 'night' : 'day', true));
  systemTheme.addEventListener('change', event => { if (!explicitTheme) setTheme(event.matches ? 'night' : 'day'); });

  // Scene presentation only. Original site.js owns every existing interaction.
  const scene = document.querySelector('.scene');
  const art = document.querySelector('.scene-art');
  const hero = document.querySelector('.hero');
  const world = document.querySelector('.painted-world');
  const motionButton = document.querySelector('.motion-toggle');
  let visible = true, stopped = false, frame = 0;
  function pauseScene() {
    scene.classList.toggle('motion-paused', !visible || document.hidden || reduced.matches || stopped);
    motionButton.hidden = reduced.matches;
  }
  function updateScroll() {
    frame = 0;
    const progress = Math.max(0, Math.min(1, (80 - hero.getBoundingClientRect().top) / hero.offsetHeight));
    const moving = !stopped && !reduced.matches && innerWidth > 800;
    art.style.marginTop = (moving ? progress * 45 : 0) + 'px';
    hero.style.setProperty('--copy-y', (moving ? progress * -24 : 0) + 'px');
    if (world) {
      // One intact painting, gently panned over the whole page. No repeated tiles or seams.
      const travel = Math.min(1, Math.max(0, -world.getBoundingClientRect().top) / Math.max(1, world.offsetHeight - innerHeight));
      world.style.setProperty('--world-shift', (!reduced.matches && !stopped ? travel * 100 : 0) + 'px');
    }
    root.style.setProperty('--read-progress', String(Math.min(1, scrollY / Math.max(1, root.scrollHeight - innerHeight))));
  }
  function sizeScene() {
    const box = scene.getBoundingClientRect();
    const width = Math.max(box.width, box.height * 1672 / 941);
    art.style.width = width + 'px';
    art.style.height = width * 941 / 1672 + 'px';
    updateScroll();
  }
  motionButton.addEventListener('click', () => {
    stopped = !stopped;
    motionButton.setAttribute('aria-pressed', String(stopped));
    motionButton.setAttribute('aria-label', stopped ? '播放动效' : '暂停动效');
    motionButton.textContent = stopped ? '播放动效' : '暂停动效';
    pauseScene(); updateScroll();
  });
  addEventListener('scroll', () => { if (!frame) frame = requestAnimationFrame(updateScroll); }, {passive:true});
  new ResizeObserver(sizeScene).observe(scene);
  new IntersectionObserver(entries => { visible = entries[0].isIntersecting; pauseScene(); }).observe(hero);
  document.addEventListener('visibilitychange', pauseScene);
  reduced.addEventListener('change', () => { pauseScene(); updateScroll(); });
  const dividers = new IntersectionObserver(entries => entries.forEach(entry => {
    if (entry.isIntersecting) { entry.target.classList.add('line-visible'); dividers.unobserve(entry.target); }
  }), {threshold:.15});
  document.querySelectorAll('.tool-divider').forEach(element => dividers.observe(element));
  root.classList.add('scroll-enhanced');

  // Keep the source hrefs intact, and resolve production-only routes from a local preview.
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href]');
    if (!link || event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const href = link.getAttribute('href');
    if (/^\/(?:app(?:\/|$)|releases\/)/.test(href)) {
      event.preventDefault();
      window.open(new URL(href, 'https://www.phonetictoolbox.com').href, '_blank', 'noopener');
    }
  });
  sizeScene(); pauseScene(); setTheme(root.dataset.theme);
})();
