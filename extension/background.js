// Holly's extension, the background worker. It connects to Holly on this PC (app/browser_link.py,
// ws://127.0.0.1:8766) with the token you pasted into its options, and does what he asks in his
// own tab, kept in a tab group called "Holly": open a page, read it, click, type, scroll, and
// take a screenshot with the numbers on. It never touches your other tabs. What's safe to do is
// decided by Holly (app/browser_steps.py); this side only carries it out.
//
// The badge on its icon: "key" no token yet (or the wrong one), "off" Holly not reachable, "!" something
// else answered on his port and was ignored, "…" acting, blank ready.

const LINK = 'ws://127.0.0.1:8766';
const PING_MS = 20000;          // keeps Chrome's background worker awake while connected
const LOAD_TIMEOUT_MS = 15000;  // for a page to load
const SETTLE_MS = 800;          // after it's loaded, for scripts to draw it
// A page that doesn't answer a script in this long has hung: said so, at once. Unbounded, a hung
// YouTube page held every request for Holly's full 20 s, and each one after (6 December).
const PAGE_TIMEOUT_MS = 8000;
const HUNG = "the page isn't answering (it may have hung)";
const SEARCH_MOVE_MS = 5000;    // after a search box's Enter, for the address to change (movedOn)
const LINK_MOVE_MS = 3000;      // after a link's click: one that stays on the page costs this
const SHOT_MAX_WIDTH = 1600;    // pixels sent to Holly: wider windows are cropped, then scaled

let ws = null;
let pingTimer = null;
let retryMs = 1000;

// The last-moment checks, here as well as in Holly: what's never pressed (filter.json, shared
// with app/browser_steps.py), and the sites you've listed in the options for him to leave alone.
importScripts('filter.js');
const filterReady = fetch(chrome.runtime.getURL('filter.json')).then(r => r.json());
const riskyReady = filterReady.then(hollyFilter);
const confirmReady = filterReady.then(hollyConfirm);  // hard to undo: only with the crew's yes

async function blockedSites() {
  const {blockedSites} = await chrome.storage.local.get('blockedSites');
  return blockedSites || [];
}

// A site on your list, or any page of it (bbc.co.uk covers www.bbc.co.uk/iplayer).
async function guardSite(url) {
  let host;
  try { host = new URL(url).hostname.toLowerCase(); } catch (e) { return; }
  for (const site of await blockedSites()) {
    const s = site.toLowerCase().replace(/^https?:\/\//, '').replace(/\/.*$/, '').replace(/^www\./, '');
    if (s && (host === s || host.endsWith('.' + s))) {
      throw new Error("that's one of the sites you've told me to leave alone");
    }
  }
}

// A website, not this PC or the home network: a page could have had him open Holly's own monitor
// (127.0.0.1:8765) or the router's settings (the code review, 2 December). As app/browser_steps.py's
// not_a_website, here too.
function guardAddress(url) {
  if (hollyLocalAddress(url)) throw new Error("that's an address on this PC or the home network, not a website");
}

// Checked against the page itself just before acting: never anything risky.
async function guardElement(tabId, n) {
  const el = await inPage(tabId, 'describe', [n]);
  if ((await riskyReady)(el)) throw new Error(`that's not one I'll press: "${el.name.slice(0, 60)}"`);
  return el;
}

function badge(text, colour, title = 'Holly') {
  chrome.action.setBadgeText({text});
  chrome.action.setBadgeBackgroundColor({color: colour});
  chrome.action.setTitle?.({title});
}

// The link -----------------------------------------------------------------------------

// One connection at a time. The alarm, start-up and the worker waking can all call this at once:
// each found no socket yet (the token's read first), so two connected, Holly kept the newer, and
// the older one's close cleared the newer and started another, round and round.
let connecting = false;

async function connect() {
  if (connecting || (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN))) return;
  connecting = true;
  try {
    const {token} = await chrome.storage.local.get('token');
    if (!token) { badge('key', '#888'); return; }
    try {
      ws = new WebSocket(LINK);
    } catch (e) {
      retry();
      return;
    }
    listen(ws, token);
  } finally {
    connecting = false;
  }
}

// The token is never sent. Each side proves it knows it (app/browser_link.py, proof): Holly first,
// and nothing he asks is done until he has. It was sent to whatever answered on 127.0.0.1:8766,
// and what that asked was done before any welcome (the code review, 2 December).
async function proof(token, who, a, b) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey('raw', enc.encode(token), {name: 'HMAC', hash: 'SHA-256'}, false, ['sign']);
  const sig = await crypto.subtle.sign('HMAC', key, enc.encode(`${who}|${a}|${b}`));
  return [...new Uint8Array(sig)].map(x => x.toString(16).padStart(2, '0')).join('');
}

function sameText(a, b) {  // compared in full, whatever differs first
  if (typeof a !== 'string' || typeof b !== 'string' || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

function listen(sock, token) {
  const nonce = [...crypto.getRandomValues(new Uint8Array(16))].map(x => x.toString(16).padStart(2, '0')).join('');
  let proven = false;   // Holly has shown he knows the token
  let trusted = false;  // and welcomed this side's answer: only now is anything he asks done
  let notHolly = false;  // what answered couldn't prove it
  sock.onopen = () => sock.send(JSON.stringify({hello: 2, version: 2, nonce}));
  sock.onmessage = async event => {
    let m;
    try { m = JSON.parse(event.data); } catch (e) { return; }
    if (!trusted) {
      if (!proven && typeof m.challenge === 'string' && m.challenge.length >= 16) {
        if (!sameText(m.proof, await proof(token, 'holly', nonce, m.challenge))) {
          notHolly = true;
          sock.close(4403, 'not Holly');  // something else on Holly's port: told nothing, does nothing
          return;
        }
        proven = true;
        sock.send(JSON.stringify({answer: await proof(token, 'extension', m.challenge, nonce)}));
      } else if (proven && m.welcome) {
        trusted = true;
        retryMs = 1000;
        badge('', '#000');
        clearInterval(pingTimer);
        pingTimer = setInterval(() => ws?.readyState === WebSocket.OPEN && ws.send('{"ping":1}'), PING_MS);
      }
      return;
    }
    if (m.id !== undefined) handle(m);
  };
  sock.onclose = event => {
    if (ws !== sock) return;  // an old socket, already replaced: not his link now
    clearInterval(pingTimer);
    ws = null;
    // 4401: Holly said the token was wrong. "!": what answered couldn't prove it knows this token:
    // the token pasted here isn't Holly's (the likelier), or something else is on his port. This
    // side can't tell which (the code review, 2 December: it only ever said "not Holly").
    if (event.code === 4401) badge('key', '#888', "Holly says the token is wrong: paste his again in the options");
    else if (notHolly) badge('!', '#c00', "The token here isn't Holly's, or something else is on his port: "
                                          + "check the token in the options");
    else badge('off', '#888', "Holly isn't running");
    if (event.code !== 4401) retry();
  };
  sock.onerror = () => {};
}

function retry() {
  setTimeout(connect, retryMs);
  retryMs = Math.min(retryMs * 2, 30000);
}

// If Chrome put the worker to sleep, an alarm wakes it to reconnect.
chrome.alarms.create('holly-link', {periodInMinutes: 0.5});
chrome.alarms.onAlarm.addListener(connect);
chrome.runtime.onStartup.addListener(connect);
chrome.runtime.onInstalled.addListener(connect);
chrome.runtime.onMessage.addListener(m => { if (m?.connect) { retryMs = 1000; connect(); } });
chrome.storage.onChanged.addListener(changes => { if (changes.token) { ws?.close(); connect(); } });
connect();

async function handle(m) {
  badge('…', '#e8a000');
  try {
    const result = await OPS[m.op](m);
    ws?.send(JSON.stringify({id: m.id, ok: true, result: result ?? null}));
  } catch (e) {
    ws?.send(JSON.stringify({id: m.id, ok: false, error: String(e?.message || e)}));
  } finally {
    badge('', '#000');
  }
}

// His tab --------------------------------------------------------------------------------

// His tab: the one he last used. If that's forgotten (session storage goes when the extension is
// reloaded) or closed, the tab showing in his "Holly" group, or the last one in it.
async function hollyTab() {
  const {tabId} = await chrome.storage.session.get('tabId');
  if (tabId !== undefined) {
    try {
      return await chrome.tabs.get(tabId);
    } catch (e) { /* closed */ }
  }
  for (const group of await chrome.tabGroups.query({title: 'Holly'})) {
    const tabs = await chrome.tabs.query({groupId: group.id});
    const tab = tabs.find(t => t.active) || tabs[tabs.length - 1];
    if (tab) {
      await chrome.storage.session.set({tabId: tab.id});
      return tab;
    }
  }
  return null;
}

// `leaving`: back, close tab, close all, which take him off the page, so they're allowed on one he
// mustn't use (the code review, 2 December: a tab taken onto the home network was stuck there).
async function needTab(leaving = false) {
  const tab = await hollyTab();
  if (!tab) throw new Error("there's no page open yet");
  if (leaving) return tab;
  await guardSite(tab.url || '');
  // Where the tab is now, too: a link or a redirect may have taken it onto the home network.
  if (/^https?:/.test(tab.url || '')) guardAddress(tab.url);
  return tab;
}

async function loaded(tabId) {
  const start = Date.now();
  while (Date.now() - start < LOAD_TIMEOUT_MS) {
    const tab = await chrome.tabs.get(tabId);
    if (tab.status === 'complete') break;
    await new Promise(r => setTimeout(r, 200));
  }
  await new Promise(r => setTimeout(r, SETTLE_MS));
}

// After something that may take the page elsewhere: a site that redraws itself in place (YouTube's
// search, its videos) never stops being "complete", so loaded() alone returned at once, and the next
// read was the old page: a video from YouTube's home page was clicked for a Gamers Nexus search
// (30 November). Waits up to `ms` for the address to change, then for the load and the settle.
async function movedOn(tabId, before, ms) {
  const start = Date.now();
  while (Date.now() - start < ms) {
    if ((await chrome.tabs.get(tabId)).url !== before) break;
    await new Promise(r => setTimeout(r, 100));
  }
  await loaded(tabId);
}

// A script run in his tab, given PAGE_TIMEOUT_MS to answer.
function inTime(promise) {
  let timer;
  return Promise.race([promise, new Promise((_, no) => { timer = setTimeout(() => no(new Error(HUNG)), PAGE_TIMEOUT_MS); })])
    .finally(() => clearTimeout(timer));
}

// page.js's functions, run in his tab.
async function inPage(tabId, name, args = []) {
  await inTime(chrome.scripting.executeScript({target: {tabId}, files: ['page.js']}));
  const [r] = await inTime(chrome.scripting.executeScript({
    target: {tabId},
    func: async (name, args) => {
      try {
        return {ok: true, value: await globalThis.holly[name](...args)};
      } catch (e) {
        return {ok: false, error: String(e?.message || e)};
      }
    },
    args: [name, args],
  }));
  if (!r?.result?.ok) throw new Error(r?.result?.error || "couldn't run on that page");
  return r.result.value;
}

// A screenshot cropped to what's labelled (on a very wide window the page sits in a strip),
// then scaled to at most SHOT_MAX_WIDTH, as a base64 JPEG.
async function crop(dataUrl, marks, frame, noted = {}) {
  let bmp = await createImageBitmap(await (await fetch(dataUrl)).blob());
  const s = bmp.width / marks.width;  // screenshot pixels per CSS pixel
  if (frame) bmp = await withFrame(bmp, s, marks, frame, noted);
  let left = 0, right = marks.width;
  if (marks.boxes.length) {
    left = Math.max(0, Math.min(...marks.boxes.map(b => b[0])) - 24);
    right = Math.min(marks.width, Math.max(...marks.boxes.map(b => b[2])) + 24);
    if (right - left < 1000) {  // not narrower than an ordinary window
      const mid = (left + right) / 2;
      left = Math.max(0, mid - 500);
      right = Math.min(marks.width, left + 1000);
    }
  }
  const sw = (right - left) * s, sh = bmp.height;
  const ow = Math.min(SHOT_MAX_WIDTH, Math.round(sw)), oh = Math.round(sh * ow / sw);
  const canvas = new OffscreenCanvas(ow, oh);
  canvas.getContext('2d').drawImage(bmp, left * s, 0, sw, sh, 0, 0, ow, oh);
  const bytes = new Uint8Array(await (await canvas.convertToBlob({type: 'image/jpeg', quality: 0.7})).arrayBuffer());
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

// How bright a box of an image is, 0 to 255 (its mean, from a small copy).
function brightness(img, x, y, w, h) {
  const c = new OffscreenCanvas(32, 18), g = c.getContext('2d');
  g.drawImage(img, x, y, Math.max(1, w), Math.max(1, h), 0, 0, 32, 18);
  const d = g.getImageData(0, 0, 32, 18).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
  return sum / (d.length / 4) / 3;
}

// The screenshot, with the video's own frame put where Chrome's photograph of it came back black
// (a full-screen YouTube video, 15 December), and his numbers drawn again over it. As it was if the
// picture isn't black there, or the frame is no brighter.
const BLACK = 12;
async function withFrame(bmp, s, marks, frame, noted = {}) {
  const [l, t, r, b] = frame.box.map(v => v * s);
  const shotLevel = brightness(bmp, l, t, r - l, b - t);
  if (shotLevel >= BLACK) return bmp;
  const pic = await createImageBitmap(await (await fetch(frame.jpeg)).blob());
  const frameLevel = brightness(pic, 0, 0, pic.width, pic.height);
  noted.note = `the video was black in Chrome's photograph (${shotLevel.toFixed(0)}/255); the page's frame `
    + (frameLevel < BLACK ? `is black too (${frameLevel.toFixed(0)}): left as it was` : `(${frameLevel.toFixed(0)}) put in its place`);
  if (frameLevel < BLACK) return bmp;  // black in the page too
  const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext('2d');
  g.drawImage(bmp, 0, 0);
  g.drawImage(pic, l, t, r - l, b - t);
  g.font = `bold ${Math.round(13 * s)}px sans-serif`;
  g.textBaseline = 'top';
  for (const [bl, bt, , , label] of marks.boxes) {  // his numbers, as page.js marks() puts them
    const x = Math.max(0, bl) * s, y = Math.max(0, bt) * s, w = g.measureText(String(label)).width + 6 * s;
    g.fillStyle = '#ffe600'; g.fillRect(x, y, w, 17 * s);
    g.strokeStyle = '#000'; g.strokeRect(x, y, w, 17 * s);
    g.fillStyle = '#000'; g.fillText(String(label), x + 3 * s, y + 2 * s);
  }
  return c.transferToImageBitmap();
}

// Run in the page's own world, through the debugger, with a person's gesture: the video page.js's
// media() marked (data-holly-video), or the page's first, and the box around it that's the
// player's (its controls come too), put full screen. As page.js's fullscreen() does.
const PLAYER_FULL_SCREEN = `(() => {
  const v = document.querySelector('[data-holly-video]') || document.querySelector('video');
  if (!v) return false;
  let box = v;
  for (let p = v.parentElement, i = 0; p && i < 4; p = p.parentElement, i++) {
    const r = p.getBoundingClientRect(), rv = v.getBoundingClientRect();
    if (Math.abs(r.width - rv.width) < 40 && Math.abs(r.height - rv.height) < 120) box = p;
  }
  return box.requestFullscreen().then(() => true, () => false);
})()`;

// Run in the page's own world: the volume through the player's own controls, where the page has
// a player that keeps its own level (YouTube's): set on the video alone, YouTube put its level
// back straight after (1 December). null where there's no such player: page.js sets the video's.
function playerVolume(which, level) {
  const p = document.getElementById('movie_player');
  if (!p || typeof p.getVolume !== 'function' || typeof p.setVolume !== 'function') return null;
  if (which === 'set') {  // to a level, 0 to 100: 0 is muted
    if (level > 0) { p.unMute(); p.setVolume(level); } else p.mute();
  } else if (which === 'mute') p.mute();
  else if (which === 'unmute') p.unMute();
  else {
    if (which === 'up' && p.isMuted()) p.unMute();  // turned down, a muted video stays muted
    p.setVolume(Math.min(100, Math.max(5, p.getVolume() + (which === 'up' ? 20 : -20))));
  }
  return p.isMuted() ? 0 : p.getVolume();
}

// His tab shown, in a window brought to the front, as go() leaves it: started with a tab already
// open from last time, and the monitor's page just opened in front, a real click on iPlayer's own
// full screen button did nothing, five times (5 December). Returns whether the window had focus.
async function toFront(tab) {
  await chrome.tabs.update(tab.id, {active: true});
  const had = (await chrome.windows.get(tab.windowId).catch(() => ({}))).focused !== false;
  await chrome.windows.update(tab.windowId, {focused: true});
  return had;
}

// Real mouse input, through the debugger (attached by the caller).
function mouse(target, type, {x, y}, extra = {}) {
  return chrome.debugger.sendCommand(target, 'Input.dispatchMouseEvent', {type, x, y, ...extra});
}

async function clickAt(target, at) {
  await mouse(target, 'mouseMoved', at);
  await mouse(target, 'mousePressed', at, {button: 'left', clickCount: 1});
  await mouse(target, 'mouseReleased', at, {button: 'left', clickCount: 1});
}

// What Holly can ask -----------------------------------------------------------------------

const OPS = {
  async title() {
    return (await hollyTab())?.title || '';
  },

  async url() {
    return (await hollyTab())?.url || 'about:blank';
  },

  // Opens the page in his tab, making the tab (in the "Holly" group) if there isn't one yet.
  async go({url}) {
    if (!/^https?:\/\//i.test(url)) throw new Error('only web pages: ' + url);
    guardAddress(url);
    await guardSite(url);
    let tab = await hollyTab();
    if (tab) {
      await chrome.tabs.update(tab.id, {url, active: true});
    } else {
      tab = await chrome.tabs.create({url, active: true});
      const groupId = await chrome.tabs.group({tabIds: [tab.id]});
      await chrome.tabGroups.update(groupId, {title: 'Holly', color: 'yellow'});
      await chrome.storage.session.set({tabId: tab.id});
    }
    await chrome.windows.update(tab.windowId, {focused: true});
    await loaded(tab.id);
  },

  async read() {
    const tab = await hollyTab();
    if (!tab || !/^https?:/.test(tab.url || '')) return [];
    await guardSite(tab.url);
    guardAddress(tab.url);
    return inPage(tab.id, 'read', [90]);
  },

  // The page's words, for a question about it (page.js text()): checked as read() is.
  async text({limit}) {
    const tab = await hollyTab();
    if (!tab || !/^https?:/.test(tab.url || '')) return '';
    await guardSite(tab.url);
    guardAddress(tab.url);
    return inPage(tab.id, 'text', [limit || 6000]);
  },

  // `confirmed`: the crew said yes to it. A button on the ask-first list (filter.json's "confirm":
  // a comment's Comment button, Clear watch history) isn't pressed without.
  async click({n, confirmed}) {
    const tab = await needTab();
    const el = await guardElement(tab.id, n);
    if (!confirmed && (await confirmReady)(el)) {
      throw new Error(`"${el.name.slice(0, 60)}" is hard to undo: the crew must say yes to it first`);
    }
    await inPage(tab.id, 'click', [n]);
    await movedOn(tab.id, tab.url, el.kind === 'link' ? LINK_MOVE_MS : 0);
  },

  async type({n, words, enter}) {
    const tab = await needTab();
    const el = await guardElement(tab.id, n);
    if (!el.kind.endsWith('box')) throw new Error(`"${el.name.slice(0, 40)}" isn't a box to type in`);
    enter = !!enter && el.kind === 'search box';  // in a form, Enter is submitting it
    await inPage(tab.id, 'type', [n, words, enter]);
    if (enter) await movedOn(tab.id, tab.url, SEARCH_MOVE_MS);
  },

  // Full screen, as a person does it: the mouse moved over the player (its controls show), then a
  // real click on its own full screen button, both through Chrome's debugger, which sends real
  // input: a script's click can't start full screen. Chrome shows its "started debugging" bar
  // only while attached, for this one step.
  // If there's no such button to be seen, or clicking it didn't do it: the player's own box is put
  // full screen from the page, with the person's gesture the debugger lends (Runtime.evaluate,
  // userGesture). YouTube's button went unseen three times on 30 November.
  async fullscreen() {
    const tab = await needTab();
    const focused = await toFront(tab);
    const target = {tabId: tab.id};
    await chrome.debugger.attach(target, '1.3');
    let how = focused ? {} : {unfocused: true};
    try {
      // Chrome's "started debugging" bar comes in after attaching and pushes the page down:
      // measured before it settles, the click lands short.
      await new Promise(r => setTimeout(r, 700));
      const middle = await inPage(tab.id, 'videoMiddle');
      if (!middle) throw new Error('no video on the page');
      await mouse(target, 'mouseMoved', middle);
      await new Promise(r => setTimeout(r, 500));
      const items = await inPage(tab.id, 'read', [150]);
      const button = items.find(e => /^(enter |go )?full ?screen\b/i.test(e.name) && e.kind !== 'link');
      if (button) {
        await guardElement(tab.id, button.n);
        const at = await inPage(tab.id, 'where', [button.n]);
        await new Promise(r => setTimeout(r, 150));
        await clickAt(target, at);
        how = {...how, button: button.name, at};
        await new Promise(r => setTimeout(r, 1000));
      }
      if (!(await inPage(tab.id, 'media')).fullscreen) {  // media() marks the player's box for it
        await chrome.debugger.sendCommand(target, 'Runtime.evaluate',
          {expression: PLAYER_FULL_SCREEN, userGesture: true, awaitPromise: true});
        how = {...how, box: true};
        await new Promise(r => setTimeout(r, 700));
      }
    } finally {
      await chrome.debugger.detach(target).catch(() => {});
    }
    if (!(await inPage(tab.id, 'media')).fullscreen) {
      const front = how.unfocused ? ' (its window was brought to the front first)' : '';
      throw new Error((how.button ? `clicked "${how.button}", and tried the player itself, but it didn't go full screen`
        : "the player wouldn't go full screen") + front);
    }
    return how;
  },

  // A real click (through the debugger) on something Holly picked: for what a script's click won't do.
  async trustedClick({n}) {
    const tab = await needTab();
    await toFront(tab);
    const target = {tabId: tab.id};
    await chrome.debugger.attach(target, '1.3');
    try {
      await guardElement(tab.id, n);
      await clickAt(target, await inPage(tab.id, 'where', [n]));
    } finally {
      await chrome.debugger.detach(target).catch(() => {});
    }
    await loaded(tab.id);
  },

  async exitFullscreen() {
    const tab = await needTab();
    await inPage(tab.id, 'exitFullscreen');
  },

  // A mini player opened to its full size by its own button, before full screen (page.js).
  async expandSmall() {
    const tab = await needTab();
    return inPage(tab.id, 'expandSmall');
  },

  // The video's state; if the page won't show its video, Chrome's own word for it: the tab is
  // making sound. `seen`: the page did show one, paused. Chrome's sound icon stays a second or two
  // after a pause, so Holly's check on a pause goes by the page's own word when it has one: only when
  // the page showed the video playing before (else the sound is something else on the page).
  async media() {
    const tab = await hollyTab();
    if (!tab || !/^https?:/.test(tab.url || '')) return {found: false};
    await guardSite(tab.url);
    guardAddress(tab.url);
    const m = await inPage(tab.id, 'media');
    if (!m.playing && (await chrome.tabs.get(tab.id)).audible) {
      return {...m, found: true, playing: true, audible: true, seen: !!m.found};
    }
    return m;
  },

  async showMedia() {
    const tab = await needTab();
    await inPage(tab.id, 'media');
    return inPage(tab.id, 'showMedia');
  },

  async pause() {
    const tab = await needTab();
    await inPage(tab.id, 'media');
    await inPage(tab.id, 'pause');
  },

  async resume() {
    const tab = await needTab();
    await inPage(tab.id, 'media');
    await inPage(tab.id, 'resume');
  },

  // The video's volume: up, down, mute or unmute, or set to a level (0 to 100).
  async volume({which, level}) {
    if (!['up', 'down', 'mute', 'unmute', 'set'].includes(which)) throw new Error('no such volume: ' + which);
    if (which === 'set' && !(Number.isInteger(level) && level >= 0 && level <= 100)) {
      throw new Error('no such level: ' + level);
    }
    const tab = await needTab();
    await inPage(tab.id, 'media');
    const [{result} = {}] = await inTime(chrome.scripting.executeScript(
      {target: {tabId: tab.id}, world: 'MAIN', func: playerVolume, args: [which, level ?? null]}));
    return result ?? inPage(tab.id, 'volume', [which, level ?? null]);
  },

  // Back or on in the video, by so many seconds (back negative).
  async seek({seconds}) {
    if (!Number.isFinite(Number(seconds))) throw new Error('no such seek: ' + seconds);
    const tab = await needTab();
    await inPage(tab.id, 'media');
    return inPage(tab.id, 'seek', [Number(seconds)]);
  },

  async back() {
    const tab = await needTab(true);
    await chrome.tabs.goBack(tab.id);
    await loaded(tab.id);
  },

  // A new tab in his group, which becomes his: a blank one, or a page.
  async newTab({url}) {
    if (url && !/^https?:\/\//i.test(url)) throw new Error('only web pages: ' + url);
    if (url) guardAddress(url);
    if (url) await guardSite(url);
    const old = await hollyTab();
    const tab = await chrome.tabs.create({url: url || 'about:blank', active: true, windowId: old?.windowId});
    const groupId = old?.groupId > -1 ? old.groupId : await chrome.tabs.group({tabIds: [tab.id]});
    if (old?.groupId > -1) await chrome.tabs.group({tabIds: [tab.id], groupId});
    else await chrome.tabGroups.update(groupId, {title: 'Holly', color: 'yellow'});
    await chrome.storage.session.set({tabId: tab.id});
    if (url) await loaded(tab.id);
  },

  // Closes all his tabs: every one in his group, or his one tab if it isn't in one.
  async closeAllTabs() {
    const tab = await needTab(true);
    const ids = tab.groupId > -1 ? (await chrome.tabs.query({groupId: tab.groupId})).map(t => t.id) : [tab.id];
    await chrome.tabs.remove(ids);
    await chrome.storage.session.remove('tabId');
    return ids.length;
  },

  // Closes his tab; the next one left in his group, if any, becomes his.
  async closeTab() {
    const tab = await needTab(true);
    const others = tab.groupId > -1 ? (await chrome.tabs.query({groupId: tab.groupId})).filter(t => t.id !== tab.id) : [];
    await chrome.tabs.remove(tab.id);
    if (others.length) {
      const next = others[others.length - 1];
      await chrome.tabs.update(next.id, {active: true});
      await chrome.storage.session.set({tabId: next.id});
    } else {
      await chrome.storage.session.remove('tabId');
    }
  },

  // His tabs, in the order Chrome shows them: every one in his "Holly" group (only his own one if
  // it isn't in one), each with whether it's the one he's on. Asked to "press play on YouTube" from
  // another of his tabs, he had no way to go to it (5 December).
  async tabs() {
    const tab = await hollyTab();
    if (!tab) return [];
    const all = tab.groupId > -1 ? await chrome.tabs.query({groupId: tab.groupId}) : [tab];
    return all.sort((a, b) => a.index - b.index)
      .map(t => ({title: t.title || '', url: t.url || '', active: t.id === tab.id}));
  },

  // Makes one of his tabs, by its place in tabs(), the one he's on, brought to the front.
  async switchTab({index}) {
    const tab = await needTab(true);
    const all = (tab.groupId > -1 ? await chrome.tabs.query({groupId: tab.groupId}) : [tab])
      .sort((a, b) => a.index - b.index);
    const to = all[Number(index)];
    if (!to) throw new Error(`he has no tab ${Number(index) + 1}`);
    await chrome.tabs.update(to.id, {active: true});
    await chrome.windows.update(to.windowId, {focused: true});
    await chrome.storage.session.set({tabId: to.id});
    await loaded(to.id);
  },

  async scroll({down, end}) {
    const tab = await needTab();
    await inPage(tab.id, 'scroll', [!!down, !!end]);
    await new Promise(r => setTimeout(r, 600));
  },

  // Where the page is scrolled to, and whether it has words typed in that closing it would lose.
  // A blank tab or Chrome's own page can't be scripted: nothing scrolled, nothing typed.
  async state() {
    const tab = await needTab();
    if (!/^https?:/.test(tab.url || '')) return {y: 0, height: 0, viewport: 0, unsaved: false};
    return inPage(tab.id, 'state');
  },

  // His tab is brought to the front first: Chrome can only photograph the tab that's showing.
  async screenshot({pairs}) {
    const tab = await needTab();
    await chrome.tabs.update(tab.id, {active: true});
    const marks = await inPage(tab.id, 'marks', [pairs]);
    try {
      const shot = await chrome.tabs.captureVisibleTab(tab.windowId, {format: 'jpeg', quality: 80});
      const frame = await inPage(tab.id, 'videoFrame').catch(() => null);
      const noted = {};
      const jpeg = await crop(shot, marks, frame, noted);
      return noted.note ? {jpeg, note: noted.note} : jpeg;  // the note: for his log
    } finally {
      await inPage(tab.id, 'marksOff');
    }
  },
};
