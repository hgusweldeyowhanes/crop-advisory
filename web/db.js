/* Local queue of scans that should wait for an agronomist. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BunaDb = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  const NAME = "bunaguard";
  const VERSION = 1;

  function open() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(NAME, VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains("queue")) db.createObjectStore("queue", { keyPath: "id" });
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  function txDone(tx) {
    return new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  async function putCase(record) {
    const db = await open();
    const tx = db.transaction("queue", "readwrite");
    tx.objectStore("queue").put(record);
    await txDone(tx);
    db.close();
    return record;
  }

  async function allCases() {
    const db = await open();
    const tx = db.transaction("queue", "readonly");
    const request = tx.objectStore("queue").getAll();
    const rows = await new Promise((resolve, reject) => {
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error);
    });
    db.close();
    rows.sort((a, b) => (a.created_at < b.created_at ? 1 : -1));
    return rows;
  }

  async function deleteCase(id) {
    const db = await open();
    const tx = db.transaction("queue", "readwrite");
    tx.objectStore("queue").delete(id);
    await txDone(tx);
    db.close();
  }

  async function markSynced(id) {
    const db = await open();
    const tx = db.transaction("queue", "readwrite");
    const store = tx.objectStore("queue");
    const current = await new Promise((resolve, reject) => {
      const request = store.get(id);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    if (current) {
      current.status = "synced";
      store.put(current);
    }
    await txDone(tx);
    db.close();
  }

  return { putCase, allCases, markSynced, deleteCase };
});
