// Holly's page script: what runs inside a web page, for his Chrome extension (background.js
// injects it) and for the Playwright test bench (app/browser_steps.py reads this file), so
// the two can't drift apart. It reads the page as a person would see it, draws the numbers on
// for a screenshot, and clicks, types and scrolls. Deciding what to do, and what's safe, is
// Holly's (app/browser_steps.py); this only does what it's told.
globalThis.holly = (() => {
  const SELECTOR = 'a[href], button, input:not([type=hidden]), textarea, select, [role=button], [role=link], '
    + '[role=tab], [role=menuitem], [role=searchbox], [role=combobox], [contenteditable=true]';

  const nameOf = el => {
    let n = el.getAttribute('aria-label') || '';
    const by = el.getAttribute('aria-labelledby');
    if (!n && by) n = by.split(' ').map(id => document.getElementById(id)?.innerText || '').join(' ');
    // YouTube's player buttons have no label, only a title, which it moves into data-title-no-tooltip
    // while the mouse is over the player: just when the full screen button is looked for.
    if (!n) n = el.innerText || el.getAttribute('title') || el.getAttribute('data-title-no-tooltip')
      || el.getAttribute('data-tooltip-title') || el.getAttribute('placeholder') || el.value || '';
    if (!n) { const img = el.querySelector('img[alt]'); if (img) n = img.alt; }
    return n.replace(/\s+/g, ' ').trim().slice(0, 140);
  };

  // Its visible text, if that isn't its name (an aria-label can say "Close" on a "Pay now" button).
  // An input button shows its value, not text (the code review, 2 December: <input type=submit
  // value="Pay now" aria-label="Close"> went by as "Close").
  const textOf = (el, name) => {
    const type = (el.type || '').toLowerCase();
    // An image button shows its picture's words: <input type=image alt="Pay now">, or a button that's
    // only <img alt="Pay now"> (the code review, 2 December).
    const shown = el.tagName === 'INPUT' && ['submit', 'button', 'reset'].includes(type) ? el.value
      : el.tagName === 'INPUT' && type === 'image' ? el.getAttribute('alt')
      : el.innerText || el.querySelector?.('img[alt]')?.alt;
    const t = (shown || '').replace(/\s+/g, ' ').trim().slice(0, 140);
    return t && t !== name ? {text: t} : {};
  };

  const kindOf = el => {
    const t = el.tagName.toLowerCase(), type = (el.getAttribute('type') || '').toLowerCase();
    const role = el.getAttribute('role');
    if (t === 'input' && ['submit', 'button', 'image'].includes(type)) return 'button';
    if (t === 'input' && ['checkbox', 'radio'].includes(type)) return type;
    if (t === 'input' || t === 'textarea' || role === 'searchbox' || role === 'combobox' || el.isContentEditable) {
      return (type === 'search' || role === 'searchbox' || /search/i.test(nameOf(el) + el.name)) ? 'search box' : 'text box';
    }
    if (t === 'select') return 'list';
    // <a role=button>: a button, as it acts (the code review, 2 December: it went as a link, past
    // the checks for buttons).
    if (role === 'button') return 'button';
    // A link only if it is one: <button role=link> is a button, with a button's checks (the code review).
    if (t === 'a' || (role === 'link' && !['button', 'input'].includes(t))) return 'link';
    return role === 'tab' ? 'tab' : 'button';
  };

  // The page and every shadow root in it, even closed ones (an extension can open those): a
  // player keeps its controls in one (iPlayer's pause, skip trailer and full screen buttons had
  // no numbers until this looked).
  const shadowOf = el => {
    if (el.shadowRoot) return el.shadowRoot;
    if (el instanceof HTMLElement && globalThis.chrome?.dom?.openOrClosedShadowRoot) {
      try { return chrome.dom.openOrClosedShadowRoot(el); } catch (e) { /* not one it'll open */ }
    }
    return null;
  };
  const roots = () => {
    const out = [document];
    const walk = root => {
      for (const el of root.querySelectorAll('*')) {
        const s = shadowOf(el);
        if (s) { out.push(s); walk(s); }
      }
    };
    walk(document);
    return out;
  };
  const queryAll = selector => roots().flatMap(r => [...r.querySelectorAll(selector)]);
  const find = n => queryAll('[data-holly-n="' + n + '"]')[0] || null;

  // The page's main video, and the element in the page itself holding it (itself, or the host of
  // the shadow root it's in): playing ones first, then the biggest. Players hide it in shadow
  // roots, even closed ones (iPlayer's showed no <video> at all), which an extension can open.
  const mainVideo = () => {
    const found = [];
    const walk = (root, host) => {
      for (const el of root.querySelectorAll('*')) {
        if (el.tagName === 'VIDEO' || el.tagName === 'AUDIO') found.push([el, host || el]);
        const shadow = shadowOf(el);
        if (shadow) walk(shadow, host || el);
      }
    };
    walk(document, null);
    let video = null, holder = null, score = -1;
    for (const [v, h] of found) {
      const r = h.getBoundingClientRect();
      const s = (v.paused ? 0 : 1e9) + (v.tagName === 'AUDIO' ? 1 : r.width * r.height);
      if (s > score) { video = v; holder = h; score = s; }
    }
    return {video, holder};
  };

  // A small note on the page, so you can see what he's doing.
  const note = text => {
    document.querySelectorAll('.holly-note').forEach(m => m.remove());
    const m = document.createElement('div');
    m.className = 'holly-note';
    m.textContent = 'Holly: ' + text;
    m.style.cssText = 'position:fixed;z-index:2147483647;right:16px;bottom:16px;max-width:420px;pointer-events:none;'
      + 'background:#111;color:#ffe600;font:600 14px/1.3 sans-serif;padding:8px 12px;border-radius:6px;'
      + 'box-shadow:0 2px 8px rgba(0,0,0,.4)';
    document.body.appendChild(m);
    setTimeout(() => m.remove(), 2500);
  };

  // The page's words as a person would read them, for a question about it ("what's this article
  // about?"): what's in view first, then what's further down, then what's scrolled past, each in
  // reading order, `limit` characters in all. Lines of text, not links and buttons as read() has.
  const words = limit => {
    const parts = {shown: [], below: [], above: []};
    // Menus and buttons aren't what a page says: on Wikipedia they took a third of the words before
    // the article began (4 December).
    const skip = 'script, style, noscript, template, svg, [aria-hidden=true], nav, [role=navigation], '
      + '[role=menu], [role=menubar], [role=toolbar], [role=tablist], button, select, [role=button]';
    // The page's main part first in each place, then the rest (headers, side panels, footers).
    const main = document.querySelector('main, [role=main], article');
    const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
    let last = null, block = null;
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const t = node.nodeValue.replace(/\s+/g, ' ').trim();
      const el = node.parentElement;
      if (!t || !el || el.closest(skip)) continue;
      if (!el.checkVisibility({visibilityProperty: true, opacityProperty: true})) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;
      const where = r.bottom <= 0 ? 'above' : r.top >= innerHeight ? 'below' : 'shown';
      // One line per block: text runs inside the same paragraph, heading or cell are joined.
      const b = el.closest('p, li, h1, h2, h3, h4, h5, h6, td, th, dd, dt, blockquote, pre, figcaption, '
        + 'article, section, div') || el;
      if (b === block && last && last.where === where) {
        last.text += ' ' + t;
      } else {
        last = {where, text: t, main: !main || main.contains(el)};
        parts[where].push(last);
        block = b;
      }
    }
    let left = limit, out = [];
    for (const [where, head] of [['shown', ''], ['below', '(further down)'], ['above', '(scrolled past)']]) {
      const lines = [];
      for (const {text} of [...parts[where].filter(x => x.main), ...parts[where].filter(x => !x.main)]) {
        if (left <= 0) break;
        const line = text.slice(0, left);
        lines.push(line);
        left -= line.length + 1;
      }
      if (lines.length) out.push(...(head ? [head] : []), ...lines);
    }
    return out.join('\n');
  };

  return {
    text(limit) {
      return words(limit || 6000);
    },

    // Every link, button and box, in reading order (what's on screen first, then below), numbered
    // on the page itself (data-holly-n) so a pick is clicked exactly.
    read(limit) {
      queryAll('[data-holly-n]').forEach(el => el.removeAttribute('data-holly-n'));
      const seen = new Set(), shown = [], below = [];
      for (const el of queryAll(SELECTOR)) {
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || !el.checkVisibility({visibilityProperty: true, opacityProperty: true})) continue;
        if (r.bottom < 0) continue;  // scrolled past
        const k = kindOf(el), n = nameOf(el);
        if (!n && !k.endsWith('box')) continue;
        const href = el.href ? String(el.href).split('#')[0] : '';
        const key = k + '|' + n + '|' + href;
        if (seen.has(key)) continue;
        seen.add(key);
        const item = {el, kind: k, name: n, ...textOf(el, n), href, type: (el.getAttribute('type') || '').toLowerCase(),
                      autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(),
                      download: el.hasAttribute('download'), below: r.top > innerHeight, top: r.top, left: r.left,
                      // opens another tab: Holly's own page doesn't move, so his check on a link skips it
                      ...(el.target === '_blank' ? {target: '_blank'} : {})};
        (item.below ? below : shown).push(item);
      }
      const order = (a, b) => (Math.abs(a.top - b.top) > 12 ? a.top - b.top : a.left - b.left);
      const all = shown.sort(order).concat(below.sort(order)).slice(0, limit);
      return all.map((it, i) => {
        it.el.setAttribute('data-holly-n', String(i));
        const {el, top, left, ...rest} = it;
        return {n: i, ...rest};
      });
    },

    // The numbers he's given, on yellow labels at each thing's top left, for a screenshot. Only
    // what's offered gets one. Returns where the labelled things are (CSS pixels), for cropping.
    marks(pairs) {
      document.querySelectorAll('.holly-mark').forEach(m => m.remove());
      const boxes = [];
      for (const [n, label] of pairs) {
        const el = find(n);
        if (!el) continue;
        const r = el.getBoundingClientRect();
        if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
        const m = document.createElement('div');
        m.className = 'holly-mark';
        m.textContent = label;
        m.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;background:#ffe600;color:#000;'
          + 'font:bold 13px/1 sans-serif;padding:2px 3px;border:1px solid #000;border-radius:3px;'
          + 'left:' + Math.max(0, r.left) + 'px;top:' + Math.max(0, r.top) + 'px';
        document.body.appendChild(m);
        boxes.push([r.left, r.top, r.right, r.bottom, label]);
      }
      return {boxes, width: innerWidth, height: innerHeight, scale: devicePixelRatio};
    },

    // What the extension checks before acting on it, read afresh from the page itself: the
    // same fields Holly was offered it by, so the same filter applies.
    describe(n) {
      const el = find(n);
      if (!el) throw new Error('that one has gone from the page');
      return {kind: kindOf(el), name: nameOf(el), ...textOf(el, nameOf(el)), href: el.href ? String(el.href).split('#')[0] : '',
              type: (el.getAttribute('type') || '').toLowerCase(),
              autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(), download: el.hasAttribute('download')};
    },

    // Where to click it for real (the extension sends the mouse there through Chrome's debugger):
    // its middle, in CSS pixels, once it's scrolled into view.
    where(n) {
      const el = find(n);
      if (!el) throw new Error('that one has gone from the page');
      el.scrollIntoView({block: 'center', inline: 'center'});
      const r = el.getBoundingClientRect();
      note('clicking "' + nameOf(el).slice(0, 60) + '"');
      return {x: r.left + r.width / 2, y: r.top + r.height / 2};
    },

    // The middle of the main video's holder, to move the mouse over: players show their controls then.
    videoMiddle() {
      const {holder} = mainVideo();
      if (!holder) return null;
      const r = holder.getBoundingClientRect();
      return {x: r.left + r.width / 2, y: r.top + r.height / 2};
    },

    // The main video's picture as the page has it, and where it shows (CSS pixels, letterboxed as
    // the player shows it), for a screenshot that came back black over it: Chrome's photograph of
    // the tab missed a full-screen YouTube video (15 December), though the page can read its frame.
    // Null with no video on show, or one whose frame the page may not read (protected, another site's).
    videoFrame() {
      const {video} = mainVideo();
      if (!video || video.tagName !== 'VIDEO' || !video.videoWidth || !video.videoHeight) return null;
      const r = video.getBoundingClientRect();
      if (r.width < 160 || r.height < 90 || r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) return null;
      const k = Math.min(r.width / video.videoWidth, r.height / video.videoHeight);
      const w = video.videoWidth * k, h = video.videoHeight * k;
      const left = r.left + (r.width - w) / 2, top = r.top + (r.height - h) / 2;
      const c = document.createElement('canvas');
      const scale = Math.min(1, 1600 / video.videoWidth);
      c.width = Math.round(video.videoWidth * scale); c.height = Math.round(video.videoHeight * scale);
      try {
        c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
        return {jpeg: c.toDataURL('image/jpeg', 0.8), box: [left, top, left + w, top + h]};
      } catch (e) {
        return null;  // a protected or another site's video: the page may not read it
      }
    },

    marksOff() {
      document.querySelectorAll('.holly-mark').forEach(m => m.remove());
    },

    click(n) {
      const el = find(n);
      if (!el) throw new Error('that one has gone from the page');
      el.scrollIntoView({block: 'center', inline: 'center'});
      note('clicking "' + nameOf(el).slice(0, 60) + '"');
      el.focus?.();
      el.click();
      return true;
    },

    // Types the words in as if typed: the value set through the browser's own setter, so pages
    // built with React and the like notice, then input and change. Enter only when asked, which
    // Holly does only for a search box: in a form, Enter would be submitting it.
    type(n, words, enter) {
      const el = find(n);
      if (!el) throw new Error('that box has gone from the page');
      el.scrollIntoView({block: 'center'});
      note('typing "' + words.slice(0, 60) + '"');
      el.setAttribute('data-holly-typed', '1');  // state(): words he typed, lost if the tab closes
      el.focus();
      if (el.isContentEditable) {
        el.textContent = words;
      } else {
        const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
        Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, words);
      }
      el.dispatchEvent(new Event('input', {bubbles: true}));
      el.dispatchEvent(new Event('change', {bubbles: true}));
      if (enter) {
        for (const type of ['keydown', 'keypress', 'keyup']) {
          el.dispatchEvent(new KeyboardEvent(type, {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true}));
        }
        // A script's Enter doesn't submit a form by itself, as a person's does: a search box's
        // form is sent here, and only a search box's.
        if (el.form && !el.form.dataset.hollySent) {
          el.form.dataset.hollySent = '1';
          setTimeout(() => { delete el.form.dataset.hollySent; }, 3000);
          el.form.requestSubmit?.();
        }
      }
      return true;
    },

    // A screenful or so; or, with `end`, right to the top or the bottom.
    scroll(down, end) {
      if (end) window.scrollTo({top: down ? document.documentElement.scrollHeight : 0, behavior: 'instant'});
      else window.scrollBy({top: down ? 700 : -700, behavior: 'instant'});
      return true;
    },

    // A video shown small (a mini player in a corner) opened to its full size with the player's own
    // button: what it's called and that it was pressed, or null if there's none. Found here, not in
    // read(): YouTube fades its mini player's controls out while it plays, and read() leaves out
    // what can't be seen, so Expand was never found and full screen kept it small (14 December).
    expandSmall() {
      const {video} = mainVideo();
      if (!video || document.fullscreenElement) return null;
      const v = video.getBoundingClientRect();
      if (v.width >= window.innerWidth * 0.4) return null;
      const near = r => r.left + r.width / 2 > v.left - 60 && r.left + r.width / 2 < v.right + 60
        && r.top + r.height / 2 > v.top - 60 && r.top + r.height / 2 < v.bottom + 60;
      const button = queryAll('button, [role=button]').find(el => {
        const r = el.getBoundingClientRect();
        return r.width >= 4 && r.height >= 4 && near(r)
          && /^\s*(expand|maximi[sz]e|open (the )?(full )?(player|video))\b/i.test(nameOf(el));
      });
      if (!button) return null;
      button.click();
      return nameOf(button);
    },

    // The main video's state, its holder marked data-holly-video: what full screen and scrolling
    // reach, from the page's own world too.
    media() {
      document.querySelectorAll('[data-holly-video]').forEach(v => v.removeAttribute('data-holly-video'));
      const {video: best, holder} = mainVideo();
      if (!best) return {found: false};
      holder.setAttribute('data-holly-video', '1');
      // Small: under 40% of the window's width, as a mini player in a corner is.
      const small = !document.fullscreenElement && best.getBoundingClientRect().width < window.innerWidth * 0.4;
      return {found: true, playing: !best.paused && !best.ended && best.readyState > 2, muted: best.muted,
              fullscreen: !!document.fullscreenElement, seconds: Math.round(best.currentTime), small,
              volume: Math.round(best.volume * 100)};
    },

    // Where the page is scrolled to, and whether anything typed into it would be lost if it closed:
    // what Holly checks after a scroll, and before closing the tab. A search box doesn't count.
    state() {
      // Only boxes Holly typed into (type() marks them), or the one the crew have the cursor in: a box
      // the page's own scripts filled in isn't anyone's typing.
      const focused = document.activeElement;
      const typed = queryAll('input, textarea, [contenteditable=true]').some(el => {
        if (!el.hasAttribute('data-holly-typed') && el !== focused) return false;
        if (kindOf(el) !== 'text box') return false;
        if (el.isContentEditable) return (el.innerText || '').trim() !== '';
        const type = (el.getAttribute('type') || 'text').toLowerCase();
        if (el.tagName === 'INPUT' && !['text', 'email', 'url', 'tel', 'number', ''].includes(type)) return false;
        return el.value !== el.defaultValue;
      });
      const doc = document.scrollingElement || document.documentElement;
      return {y: Math.round(window.scrollY), height: Math.round(doc.scrollHeight),
              viewport: Math.round(window.innerHeight), unsaved: typed};
    },

    // Brings the video into view, centred, as you'd scroll to it yourself.
    showMedia() {
      const v = document.querySelector('[data-holly-video]');
      if (!v) return false;
      v.scrollIntoView({block: 'center', behavior: 'instant'});
      return true;
    },

    // Full screen needs a person's gesture: the extension calls this through Chrome's debugger,
    // which lends it one. The player's own box goes full screen where there is one, so its
    // controls come too.
    fullscreen() {
      const v = document.querySelector('[data-holly-video]') || document.querySelector('video');
      if (!v) throw new Error('no video on the page');
      let box = v;
      for (let p = v.parentElement, i = 0; p && i < 4; p = p.parentElement, i++) {
        const r = p.getBoundingClientRect(), rv = v.getBoundingClientRect();
        if (Math.abs(r.width - rv.width) < 40 && Math.abs(r.height - rv.height) < 120) box = p;
      }
      return box.requestFullscreen().then(() => true);
    },

    exitFullscreen() {
      if (document.fullscreenElement) document.exitFullscreen();
      return true;
    },

    // Back or on in the video, by so many seconds (back negative): where it is after.
    seek(seconds) {
      const v = mainVideo().video;
      if (!v) throw new Error('no video on the page');
      const end = Number.isFinite(v.duration) ? v.duration - 1 : Infinity;
      v.currentTime = Math.min(end, Math.max(0, v.currentTime + Number(seconds)));
      note((seconds < 0 ? 'back ' : 'on ') + Math.abs(seconds) + ' s');
      return Math.round(v.currentTime);
    },

    pause() {
      const v = mainVideo().video;
      if (!v) throw new Error('nothing playing on the page');
      note('pausing');
      v.pause();
      return true;
    },

    resume() {
      const v = mainVideo().video;
      if (!v) throw new Error('nothing to play on the page');
      note('playing');
      return v.play().then(() => true);
    },

    // The video's own volume, as its slider sets it: up or down a fifth, mute or unmute. Its
    // level after, 0 to 100.
    volume(which, level) {
      const v = mainVideo().video;
      if (!v) throw new Error('no video on the page');
      if (which === 'set') {  // to a level, 0 to 100: 0 is muted
        if (level > 0) { v.muted = false; v.volume = level / 100; } else v.muted = true;
      } else if (which === 'mute') v.muted = true;
      else if (which === 'unmute') v.muted = false;
      else {
        if (which === 'up') v.muted = false;  // turned down, a muted video stays muted: not made louder
        v.volume = Math.min(1, Math.max(0.05, v.volume + (which === 'up' ? 0.2 : -0.2)));
      }
      note(which === 'mute' ? 'muted' : 'volume ' + Math.round(v.volume * 100));
      return v.muted ? 0 : Math.round(v.volume * 100);
    },

    note,
  };
})();
