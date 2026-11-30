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
