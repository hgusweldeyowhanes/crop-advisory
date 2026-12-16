const CACHE = "bunaguard-v5";
const FILES = [
  "/",
  "/index.html",
  "/styles.css",
  "/app.js?v=5",
  "/infer.js?v=5",
  "/rag.js?v=5",
  "/db.js?v=5",
  "/manifest.json",
  "/model/model.json",
  "/kb/manuals.json",
  "/study.json",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/samples/real_healthy.png",
  "/samples/real_rust.png",
  "/samples/real_miner.png",
  "/samples/real_eye.png",
  "/samples/real_phoma.png",
  "/samples/lab_healthy.png",
  "/samples/lab_rust.png",
  "/samples/lab_berry.png",
  "/samples/lab_eye.png",
  "/samples/lab_miner.png",
  "/samples/field_rust.png",
  "/samples/glare.png",
  "/samples/blur.png",
  "/samples/soil.png",
  "/samples/grass.png",
  "/samples/magenta.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key)))).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/v1/")) return;
  event.respondWith(
    fetch(event.request)
      .then((response) => {
        if (response && response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        }
        return response;
      })
      .catch(() => caches.match(event.request))
  );
});
