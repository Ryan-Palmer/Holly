// What Holly may never press: filter.json's patterns, the same ones app/browser_steps.py offers him
// by. The extension checks them again before every click and keystroke, so even a mistake on
// Holly's side can't press "Pay". Used by background.js (importScripts) and by
// tests/test_filter_parity.py (under Node), which checks this agrees with Python's risky().
globalThis.hollyFilter = patterns => {
  const re = key => new RegExp(patterns[key], 'i');
  const name = re('name'), href = re('href'), money = re('money'), moneyButton = re('money_button');
  return el => Boolean(
    name.test(el.name || '') || money.test(el.name || '') || href.test(el.href || '')
    || (el.kind !== 'link' && moneyButton.test(el.name || ''))
    || el.type === 'password' || (el.autocomplete || '').startsWith('cc-') || el.download);
};
