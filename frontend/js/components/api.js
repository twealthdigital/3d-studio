let key = "";
try { key = localStorage.getItem("studioKey") || ""; } catch {}

export async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { "X-Access-Key": key } });
  if (res.status === 401) {
    const entered = window.prompt("Enter the access key");
    if (entered) {
      key = entered.trim();
      try { localStorage.setItem("studioKey", key); } catch {}
      return api(path, options);
    }
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res;
}
