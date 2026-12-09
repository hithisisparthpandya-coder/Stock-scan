// App shell cached for offline; scan data always fetched fresh, falling back to the last copy.
const CACHE = "atm-scan-v9";
const SHELL = ["./", "index.html", "manifest.webmanifest", "icon-192.png", "icon-512.png", "atm-mark.svg", "fonts/oswald-latin-700-normal.woff2", "fonts/archivo-latin-400-normal.woff2", "fonts/archivo-latin-600-normal.woff2", "fonts/archivo-latin-700-normal.woff2", "fonts/archivo-latin-800-normal.woff2"];
self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return;
  if (url.pathname.includes("/data/") && url.pathname.endsWith(".json")) {
    // data files: always the network, falling back to the last copy. Keyed by path without the ?t= cache-buster,
    // so each file is stored once (the old per-URL copies grew by ~36 MB a market day).
    const key = new Request(url.origin + url.pathname);
    e.respondWith(fetch(e.request).then(r => {
      if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(key, copy)); }
      return r;
    }).catch(() => caches.match(key)));
    return;
  }
  // app shell: always the network, skipping the browser's 10-minute HTTP cache, so a new version shows at once
  e.respondWith(fetch(e.request, {cache: "no-store"}).then(r => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }
    return r;
  }).catch(() => caches.match(e.request)));
});
