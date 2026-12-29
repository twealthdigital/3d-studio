const TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX = 8;

export function createUploader({ drop, input, thumbs, onChange, onError }) {
  let files = [];
  let multi = false;

  function render() {
    thumbs.querySelectorAll("img").forEach((img) => URL.revokeObjectURL(img.src));
    thumbs.replaceChildren(...files.map((file, i) => {
      const fig = document.createElement("figure");
      const img = Object.assign(document.createElement("img"), { src: URL.createObjectURL(file), alt: file.name });
      const del = Object.assign(document.createElement("button"), { textContent: "×", type: "button" });
      del.setAttribute("aria-label", `Remove ${file.name}`);
      del.onclick = () => { files.splice(i, 1); render(); };
      fig.append(img, del);
      return fig;
    }));
    onChange(files);
  }

  function add(list) {
    const good = [...list].filter((f) => TYPES.includes(f.type) && f.size <= 10 * 1024 * 1024);
    onError(good.length < list.length ? "Some files were skipped. Use JPG, PNG or WEBP under 10 MB." : "");
    if (!good.length) return;
    files = multi ? [...files, ...good].slice(0, MAX) : [good[0]];
    render();
  }

  input.onchange = () => { add(input.files); input.value = ""; };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); add(e.dataTransfer.files); };

  return {
    setMulti(value) {
      multi = value;
      input.multiple = value;
      if (!multi) files = files.slice(0, 1);
      render();
    },
  };
}
