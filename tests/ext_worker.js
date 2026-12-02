// Runs the extension's background worker (extension/background.js) under Node, with Chrome's APIs
// stubbed, against a link on the port given: for tests/test_extension_handshake.py.
//   node tests/ext_worker.js PORT TOKEN
// It prints each badge it sets, as "badge TEXT", and exits after a few seconds.
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const [port, token] = process.argv.slice(2);
const dir = path.join(__dirname, '..', 'extension');
const noop = () => {};
const event = {addListener: noop};
const chrome = {
  action: {setBadgeText: ({text}) => console.log(`badge ${text || '(ready)'}`), setBadgeBackgroundColor: noop},
  alarms: {create: noop, onAlarm: event},
  runtime: {getURL: f => path.join(dir, f), onInstalled: event, onStartup: event, onMessage: event},
  storage: {local: {get: async () => ({token})}, session: {get: async () => ({}), set: async () => {}},
            onChanged: event},
  tabs: {query: async () => [], get: async () => ({url: 'https://tv.example/'})},
  tabGroups: {query: async () => []},
};
const context = {
  chrome, console, setTimeout, clearTimeout, setInterval, clearInterval, TextEncoder, crypto: globalThis.crypto,
  WebSocket: globalThis.WebSocket, URL,
  fetch: async f => ({json: async () => JSON.parse(fs.readFileSync(f, 'utf8'))}),
};
context.self = context;
context.importScripts = f => vm.runInContext(fs.readFileSync(path.join(dir, f), 'utf8'), context);
vm.createContext(context);
const source = fs.readFileSync(path.join(dir, 'background.js'), 'utf8')
  .replace("'ws://127.0.0.1:8766'", `'ws://127.0.0.1:${port}'`);
vm.runInContext(source, context);
setTimeout(() => process.exit(0), 4000);
