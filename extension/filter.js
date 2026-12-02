// What Holly may never press: filter.json's patterns, the same ones app/browser_steps.py offers him
// by. The extension checks them again before every click and keystroke, so even a mistake on
// Holly's side can't press "Pay". Used by background.js (importScripts) and by
// tests/test_filter_parity.py (under Node), which checks this agrees with Python's risky().
// Is this address on this PC or the home network, not a website? As app/browser_steps.py's
// not_a_website. Chrome writes "127.1" as 127.0.0.1 itself, but "[::ffff:127.0.0.1]" as
// "[::ffff:7f00:1]": decoded here (the code review, 2 December).
globalThis.hollyLocalAddress = url => {
  let host;
  try { host = new URL(url).hostname.toLowerCase().replace(/\.$/, '').replace(/^\[|\]$/g, ''); } catch (e) { return false; }
  const mapped = host.match(/^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
  if (mapped) {
    const hi = parseInt(mapped[1], 16), lo = parseInt(mapped[2], 16);
    host = [hi >> 8, hi & 255, lo >> 8, lo & 255].join('.');
  } else if (/^::ffff:\d+\.\d+\.\d+\.\d+$/.test(host)) {
    host = host.slice(7);
  }
  const v4 = host.match(/^(\d+)\.(\d+)\.(\d+)\.(\d+)$/);
  return Boolean(!host.includes('.') && !host.includes(':')
    || /\.(localhost|local|lan|home|internal|arpa)$/.test(host)
    || (v4 && (+v4[1] === 10 || +v4[1] === 127 || +v4[1] === 0 || (+v4[1] === 169 && +v4[2] === 254)
               || (+v4[1] === 172 && +v4[2] >= 16 && +v4[2] <= 31) || (+v4[1] === 192 && +v4[2] === 168)
               || (+v4[1] === 100 && +v4[2] >= 64 && +v4[2] <= 127)))
    || (host.includes(':') && (host === '::1' || host === '::' || /^(fc|fd|fe8|fe9|fea|feb)/.test(host))));
};

globalThis.hollyFilter = patterns => {
  const re = key => new RegExp(patterns[key], 'i');
  const name = re('name'), href = re('href'), money = re('money'), moneyButton = re('money_button');
  // Its name, and its text where that's another (browser_steps._words).
  const words = el => [el.name || ''].concat(el.text ? [el.text] : []);
  return el => Boolean(
    words(el).some(w => name.test(w) || money.test(w)) || href.test(el.href || '')
    || (/^https?:\/\//i.test(el.href || '') && hollyLocalAddress(el.href))
    || (el.kind !== 'link' && words(el).some(w => moneyButton.test(w)))
    || el.type === 'password' || (el.autocomplete || '').startsWith('cc-') || el.download);
};

// What he may press only once the crew have said yes: allowed, but one-way (filter.json's "confirm"
// list: a comment's Comment button, clearing history). A button, not a link or a box. Python's
// needs_confirming() is the same; the extension refuses a click on one unless Holly says it's confirmed.
globalThis.hollyConfirm = patterns => {
  const confirm = new RegExp(patterns.confirm.join('|'), 'i');
  return el => Boolean(el.kind !== 'link' && !(el.kind || '').endsWith('box')
                       && [el.name || ''].concat(el.text ? [el.text] : []).some(w => confirm.test(w)));
};
