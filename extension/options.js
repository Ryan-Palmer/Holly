// The token, pasted once and kept in the extension's own storage.
const box = document.getElementById('token');
const status = document.getElementById('status');

chrome.storage.local.get('token').then(({token}) => {
  if (token) status.textContent = 'A token is saved.';
});

document.getElementById('save').addEventListener('click', async () => {
  const token = box.value.trim();
  if (!token) { status.textContent = 'Paste the token first.'; return; }
  await chrome.storage.local.set({token});
  box.value = '';
  chrome.runtime.sendMessage({connect: true});
  status.textContent = 'Saved. The badge goes blank once Holly is connected.';
});

// The sites he won't use: one a line, kept as a list.
const sites = document.getElementById('sites');
const sitesStatus = document.getElementById('sitesStatus');

chrome.storage.local.get('blockedSites').then(({blockedSites}) => {
  sites.value = (blockedSites || []).join('\n');
});

document.getElementById('saveSites').addEventListener('click', async () => {
  const list = sites.value.split('\n').map(s => s.trim()).filter(Boolean);
  await chrome.storage.local.set({blockedSites: list});
  sitesStatus.textContent = list.length ? `Saved: he'll leave ${list.length} site${list.length > 1 ? 's' : ''} alone.`
                                        : 'Saved: no sites listed.';
});
