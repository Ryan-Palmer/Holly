// What Holly may never press: filter.json's patterns, the same ones app/browser_steps.py offers him
// by. The extension checks them again before every click and keystroke, so even a mistake on
// Holly's side can't press "Pay". Used by background.js (importScripts) and by
// tests/test_filter_parity.py (under Node), which checks this agrees with Python's risky().
globalThis.hollyFilter = patterns => {
  const re = key => new RegExp(patterns[key], 'i');
  const name = re('name'), href = re('href'), money = re('money'), moneyButton = re('money_button');
  // Its name, and its text where that's another (browser_steps._words).
  const words = el => [el.name || ''].concat(el.text ? [el.text] : []);
  return el => Boolean(
    words(el).some(w => name.test(w) || money.test(w)) || href.test(el.href || '')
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
