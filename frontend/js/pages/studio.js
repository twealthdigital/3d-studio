import { api } from "../components/api.js";
import { createUploader } from "../components/uploader.js";
import { createViewer } from "../components/viewer.js";

const $ = (id) => document.getElementById(id);
const LABELS = { queued: "Waiting in queue", preprocessing: "Preparing images",
  reconstructing: "Building 3D shape", texturing: "Creating texture" };

function choose(group, button) {
  group.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b === button));
}

export function initStudio() {
  let files = [];
  let jobId = null;
  let busy = false;

  const status = (text, error = false) => {
    $("status").textContent = text;
    $("status").classList.toggle("error", error);
  };
  const refresh = () => { $("generate").disabled = busy || !files.length; };

  let viewer = null;
  try { viewer = createViewer($("viewport")); }
  catch { status("This browser cannot show 3D (WebGL is off).", true); }

  async function show(buffer) {
    await viewer?.load(buffer);
    $("empty").hidden = true;
  }

  const uploader = createUploader({
    drop: $("drop"), input: $("file"), thumbs: $("thumbs"),
    onChange: (next) => { files = next; refresh(); },
    onError: (msg) => status(msg, Boolean(msg)),
  });

  $("modes").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    choose($("modes"), b);
    uploader.setMulti(b.dataset.mode === "multi");
  };
  $("styles").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    choose($("styles"), b);
    viewer?.setStyle(b.dataset.style);
  };
  $("views").onclick = (e) => { const b = e.target.closest("button"); if (b) viewer?.view(b.dataset.view); };
  const light = () => viewer?.setLight(Number($("light").value), Number($("angle").value));
  $("light").oninput = light;
  $("angle").oninput = light;
  $("shadows").onchange = (e) => viewer?.setShadows(e.target.checked);

  $("open").onclick = () => $("local").click();
  $("local").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      await show(await file.arrayBuffer());
      jobId = null;
      $("downloads").hidden = true;
      status(`Viewing your file ${file.name} (not generated here)`);
    } catch { status("That file is not a readable GLB.", true); }
  };

  $("generate").onclick = async () => {
    busy = true; refresh();
    $("downloads").hidden = true;
    try {
      const form = new FormData();
      files.forEach((f) => form.append("files", f));
      status("Uploading");
      let job = await (await api("api/jobs", { method: "POST", body: form })).json();
      while (!["done", "failed"].includes(job.status)) {
        status(LABELS[job.status] ?? job.status);
        await new Promise((r) => setTimeout(r, 1500));
        job = await (await api(`api/jobs/${job.id}`)).json();
      }
      if (job.status === "failed") throw new Error(job.error);
      await show(await (await api(`api/jobs/${job.id}/download/glb`)).arrayBuffer());
      jobId = job.id;
      $("downloads").hidden = false;
      status([`Done with ${job.engine}. ${job.stats.faces.toLocaleString()} faces.`, ...job.warnings].join(" "));
    } catch (err) {
      status(err.message, true);
    } finally {
      busy = false; refresh();
    }
  };

  $("downloads").onclick = async (e) => {
    const fmt = e.target.closest("button")?.dataset.format;
    if (!fmt || !jobId) return;
    try {
      const res = await api(`api/jobs/${jobId}/download/${fmt}`);
      const name = /filename="(.+?)"/.exec(res.headers.get("Content-Disposition"))?.[1] ?? `model.${fmt}`;
      const url = URL.createObjectURL(await res.blob());
      Object.assign(document.createElement("a"), { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (err) { status(err.message, true); }
  };

  fetch("api/health").then((r) => r.json())
    .then((h) => { $("engine").textContent = `Engine: ${h.engine}`; })
    .catch(() => { $("engine").textContent = "Server offline"; });
}
