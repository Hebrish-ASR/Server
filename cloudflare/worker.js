// Hebrish Server API proxy: serves a hosted Hebrish Server (for example the Modal deploy in
// ../modal/hebrish_modal.py) on your own hostname, such as api.example.com.
// It forwards every request unchanged (method, path, query, headers, streamed body) to UPSTREAM.
// Authentication stays with the upstream: the Modal app checks `Authorization: Bearer <HEBRISH_API_KEY>`,
// so a request without the key gets the upstream's 401. The worker adds no key of its own.
export default {
  async fetch(request, env) {
    const upstream = (env.UPSTREAM || "").replace(/\/+$/, "");
    if (!upstream) return Response.json({ error: "UPSTREAM is not set" }, { status: 500 });
    const url = new URL(request.url);
    const target = upstream + url.pathname + url.search;
    const headers = new Headers(request.headers);
    headers.delete("host");
    const init = { method: request.method, headers, redirect: "manual" };
    if (!["GET", "HEAD"].includes(request.method)) {
      init.body = request.body;
      init.duplex = "half";
    }
    return fetch(target, init);
  },
};
