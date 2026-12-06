/* Evan Saksa — site script (v3). No libraries.
   Hero entrance, scroll reveals, the homelab
   diagram drawing itself, a scroll line under the nav and a slow drift
   on the photograph. All of it is skipped under "reduce motion". */
(function () {
  'use strict';

  var root = document.documentElement;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function each(sel, fn, scope) {
    Array.prototype.forEach.call((scope || document).querySelectorAll(sel), fn);
  }

  /* ---- split text into word spans ---- */
  function splitWords(el, outerClass, innerClass) {
    var words = el.textContent.trim().split(/\s+/);
    var out = [];
    el.textContent = '';
    words.forEach(function (w, i) {
      var outer = document.createElement('span');
      outer.className = outerClass;
      if (innerClass) {
        var inner = document.createElement('span');
        inner.className = innerClass;
        inner.textContent = w;
        outer.appendChild(inner);
      } else {
        outer.textContent = w;
      }
      el.appendChild(outer);
      if (i < words.length - 1) el.appendChild(document.createTextNode(' '));
      out.push(outer);
    });
    return out;
  }

  /* ---- hero entrance: the heading rises line by line ---- */
  var started = false;
  function startHero() {
    if (started) return;
    started = true;
    var h1 = document.querySelector('.hero h1');
    if (h1 && !reduce) {
      var masks = splitWords(h1, 'wm', 'wi');
      var line = -1, last = null;
      masks.forEach(function (m) {
        var t = m.offsetTop;
        if (last === null || Math.abs(t - last) > 4) { line += 1; last = t; }
        m.firstChild.style.setProperty('--l', line);
      });
      root.style.setProperty('--after', line + 1);
      root.classList.add('split');
    }
    root.classList.remove('pre');
    requestAnimationFrame(function () {
      requestAnimationFrame(function () { root.classList.add('go'); });
    });
  }
  if (document.fonts && document.fonts.ready && !reduce) {
    document.fonts.ready.then(startHero);
    setTimeout(startHero, 600);
  } else {
    startHero();
  }

  /* ---- order demo preview: scale the live page to its frame ---- */
  each('.demo-frame', function (frame) {
    function fit() { frame.style.setProperty('--s', (frame.clientWidth / 880).toFixed(4)); }
    fit();
    if (window.ResizeObserver) { new ResizeObserver(fit).observe(frame); }
    else { window.addEventListener('resize', fit); }
  });

  /* ---- ZipList: step through one listing's path, in step with the list beside it ---- */
  each('.zip', function (zip) {
    var marks = zip.querySelectorAll('[data-s]');
    var steps = zip.querySelectorAll('.steps li');
    var flow = zip.querySelector('.flow');
    if (!steps.length || !flow) return;
    var current = 0, timer = null, held = false, inView = false;
    function show(n) {
      current = n;
      Array.prototype.forEach.call(marks, function (el) {
        el.classList.toggle('is-on', (' ' + el.getAttribute('data-s') + ' ').indexOf(' ' + n + ' ') !== -1);
      });
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } }
    function run() {
      stop();
      if (reduce || held || !inView) return;
      timer = setInterval(function () { show(current % steps.length + 1); }, 3000);
    }
    Array.prototype.forEach.call(steps, function (li, i) {
      li.addEventListener('mouseenter', function () { held = true; stop(); show(i + 1); });
      li.addEventListener('mouseleave', function () { held = false; run(); });
      li.addEventListener('click', function () { show(i + 1); run(); });
    });
    if (reduce || !('IntersectionObserver' in window)) return;
    new IntersectionObserver(function (entries) {
      inView = entries[0].isIntersecting;
      if (inView && !current) show(1);
      run();
    }, { threshold: 0.15 }).observe(flow);
  });

  /* ---- scroll reveals, scroll line, photo drift ---- */
  var heavy = !reduce;
  var shiftEl = heavy ? document.querySelector('.portrait-shift') : null;

  if (heavy) {
    each('[data-rs]', function (group) {
      Array.prototype.forEach.call(group.children, function (child, i) {
        child.setAttribute('data-r', '');
        child.style.setProperty('--i', i);
      });
    });
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) { entry.target.classList.add('seen'); io.unobserve(entry.target); }
        });
      }, { rootMargin: '0px 0px -12% 0px', threshold: 0.05 });
      each('[data-r], .lab', function (el) { io.observe(el); });
    } else {
      each('[data-r], .lab', function (el) { el.classList.add('seen'); });
    }
  }

  /* ---- one scroll handler for everything ---- */
  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      if (heavy) {
        var max = document.documentElement.scrollHeight - window.innerHeight;
        root.style.setProperty('--progress', max > 0 ? (window.scrollY / max).toFixed(4) : '0');
        if (shiftEl) {
          var cap = shiftEl.offsetHeight * 0.045;
          shiftEl.style.setProperty('--shift', Math.min(window.scrollY * 0.06, cap).toFixed(1) + 'px');
        }
      }
    });
  }
  if (heavy) {
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    onScroll();
  }
})();
