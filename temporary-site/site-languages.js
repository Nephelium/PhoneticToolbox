// Ordinary links remain usable when JavaScript is unavailable.
(() => {
  'use strict';
  const picker = document.querySelector('.language-picker');
  const header = document.querySelector('.site-header');
  if (!picker || !header) return;

  const summary = picker.querySelector('summary');
  const options = [...picker.querySelectorAll('.language-option')];
  const navigation = header.querySelector('.site-nav');
  const drawer = header.querySelector('.nav-drawer');
  const drawerToggle = drawer?.querySelector('summary');
  let headerFrame = 0;

  function fitHeader() {
    headerFrame = 0;
    if (innerWidth <= 767) {
      header.dataset.layout = 'mobile';
      return;
    }
    if (!navigation) return;
    // Measure labels with actual fonts and spacing off-screen.
    const measure = navigation.cloneNode(true);
    measure.setAttribute('aria-hidden', 'true');
    measure.inert = true;
    measure.removeAttribute('id');
    measure.querySelectorAll('[id]').forEach(node => node.removeAttribute('id'));
    Object.assign(measure.style, {
      position: 'fixed',
      left: '-100000px',
      top: '0',
      visibility: 'hidden',
      display: 'flex',
      flexWrap: 'nowrap',
      width: 'max-content',
      maxWidth: 'none',
    });
    measure.querySelectorAll(':scope > a').forEach(node => {
      Object.assign(node.style, {
        width: 'max-content',
        maxWidth: 'none',
        flex: 'none',
        whiteSpace: 'nowrap',
      });
    });
    header.append(measure);
    const navWidth = measure.getBoundingClientRect().width;
    measure.remove();

    const style = getComputedStyle(header);
    const available = header.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const brandWidth = header.querySelector('.brand').getBoundingClientRect().width;
    const actionsWidth = header.querySelector('.header-actions').getBoundingClientRect().width;
    const gap = parseFloat(style.columnGap) || 12;
    const required = brandWidth + actionsWidth + navWidth + 2 * gap;
    header.dataset.layout = required <= available - 8 ? 'single' : 'stacked';
  }

  function queueHeader() {
    if (!headerFrame) headerFrame = requestAnimationFrame(fitHeader);
  }

  addEventListener('resize', queueHeader, {passive: true});
  document.fonts?.ready.then(queueHeader);
  fitHeader();

  // Keep language picker and mobile drawer mutually exclusive.
  picker.addEventListener('toggle', () => {
    if (picker.open && drawer) drawer.open = false;
  });
  drawer?.addEventListener('toggle', () => {
    if (drawer.open) picker.open = false;
  });

  // Full keyboard navigation for language options.
  summary.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      picker.open = true;
      const target = event.key === 'ArrowUp' ? options[options.length - 1] : options[0];
      target?.focus();
    }
  });

  options.forEach((link, idx) => {
    link.addEventListener('keydown', event => {
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        options[(idx + 1) % options.length]?.focus();
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        options[(idx - 1 + options.length) % options.length]?.focus();
      } else if (event.key === 'Home') {
        event.preventDefault();
        options[0]?.focus();
      } else if (event.key === 'End') {
        event.preventDefault();
        options[options.length - 1]?.focus();
      }
    });
    link.addEventListener('click', () => {
      const target = new URL(link.href);
      target.hash = '';
      link.href = target.href;
    });
  });

  picker.addEventListener('focusout', event => {
    const next = event.relatedTarget;
    if (next && !picker.contains(next)) picker.open = false;
  });

  drawer?.addEventListener('focusout', event => {
    const next = event.relatedTarget;
    if (next && !drawer.contains(next)) drawer.open = false;
  });

  drawer?.querySelectorAll('a').forEach(link => {
    link.addEventListener('click', () => {
      drawer.open = false;
    });
  });

  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    if (picker.open) {
      picker.open = false;
      summary.focus({preventScroll: true});
    } else if (drawer?.open) {
      drawer.open = false;
      drawerToggle?.focus({preventScroll: true});
    }
  });

  document.addEventListener('pointerdown', event => {
    if (!picker.contains(event.target)) picker.open = false;
    if (drawer && !drawer.contains(event.target)) drawer.open = false;
  });
})();

(() => {
  'use strict';
  const dialog = document.getElementById('voxfigura-popup');
  if (!dialog || typeof dialog.showModal !== 'function') return;

  const key = 'ptb-voxfigura-popup-seen-v1';

  function readSeen() {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function markSeen() {
    try {
      localStorage.setItem(key, '1');
      return localStorage.getItem(key) === '1';
    } catch {
      return false;
    }
  }

  function openPopup(force) {
    if (!force && !markSeen()) return;
    if (force) markSeen();
    if (!dialog.open) {
      dialog.showModal();
      document.body.style.overflow = 'hidden';
    }
  }

  function closePopup() {
    document.body.style.overflow = '';
    if (dialog.open) dialog.close();
  }

  dialog.querySelectorAll('[data-vf-close]').forEach(btn => {
    btn.addEventListener('click', closePopup);
  });

  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    ) {
      closePopup();
    }
  });

  dialog.addEventListener('close', () => {
    document.body.style.overflow = '';
    if (location.hash === '#voxfigura') {
      try {
        history.replaceState(null, '', location.pathname + location.search);
      } catch {}
    }
  });

  window.addEventListener('hashchange', () => {
    if (location.hash === '#voxfigura') openPopup(true);
  });

  if (location.hash === '#voxfigura') {
    openPopup(true);
  } else if (readSeen() !== '1') {
    openPopup(false);
  }
})();
