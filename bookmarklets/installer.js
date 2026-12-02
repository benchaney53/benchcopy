function installBookmarklet(action) {
  const bookmarkURL = 'javascript:' + encodeURIComponent('void (' + action.toString() + ')()');
  document.getElementById('bookmark').href = bookmarkURL;
  const field = document.getElementById('url');
  field.value = bookmarkURL;
  document.getElementById('copy').onclick = async () => {
    try { await navigator.clipboard.writeText(bookmarkURL); document.getElementById('copied').textContent = 'Copied'; }
    catch { field.focus(); field.select(); document.getElementById('copied').textContent = 'Press Ctrl+C to copy.'; }
  };
}
