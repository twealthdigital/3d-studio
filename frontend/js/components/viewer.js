import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const DIRECTIONS = { front: [0, 0, 1], back: [0, 0, -1], left: [-1, 0, 0], right: [1, 0, 0],
  top: [0, 1, 0.001], bottom: [0, -1, 0.001], reset: [0.7, 0.45, 1] };

export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x333844, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.normalBias = 0.02;
  scene.add(sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new THREE.ShadowMaterial({ opacity: 0.35 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground, new THREE.GridHelper(4, 20, 0x2b3038, 0x1b1f25));

  const clay = new THREE.MeshStandardMaterial({ color: 0xe9e7e3, roughness: 0.85, side: THREE.DoubleSide });
  const wireBase = new THREE.MeshBasicMaterial({ color: 0x14171c, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  let model = null;
  let style = "color";
  let radius = 1;
  const target = new THREE.Vector3();

  function view(name) {
    const distance = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2))
      / Math.min(1, camera.aspect);
    camera.position.set(...DIRECTIONS[name]).normalize().multiplyScalar(distance).add(target);
    controls.target.copy(target);
    ground.visible = name !== "bottom";
    controls.update();
  }

  function setStyle(next) {
    style = next;
    model?.traverse((o) => {
      if (!o.isMesh) return;
      o.material = { clay, wire: wireBase, color: o.userData.original }[style];
      o.userData.overlay.forEach((x) => { x.visible = style === "wire"; });
    });
  }

  function dispose(root) {
    root.traverse((o) => {
      o.geometry?.dispose();
      const m = o.userData.original ?? (o.userData.helper ? o.material : null);
      m?.map?.dispose();
      m?.dispose();
    });
  }

  async function load(buffer) {
    const gltf = await new GLTFLoader().parseAsync(buffer, "");
    if (model) { scene.remove(model); dispose(model); }
    model = gltf.scene;
    const meshes = [];
    model.traverse((o) => o.isMesh && meshes.push(o));
    for (const o of meshes) {
      o.castShadow = true;
      o.userData.original = o.material;
      o.material.side = THREE.DoubleSide;
      const lines = new THREE.LineSegments(new THREE.WireframeGeometry(o.geometry),
        new THREE.LineBasicMaterial({ color: 0x8fd3ff }));
      const dots = new THREE.Points(o.geometry.clone(), new THREE.PointsMaterial({ color: 0xffffff, size: 2, sizeAttenuation: false }));
      lines.userData.helper = dots.userData.helper = true;
      o.userData.overlay = o.geometry.attributes.position.count < 20000 ? [lines, dots] : [lines];
      o.add(...o.userData.overlay);
    }
    scene.add(model);
    const box = new THREE.Box3().setFromObject(model);
    box.getCenter(target);
    radius = box.getSize(new THREE.Vector3()).length() / 2 || 1;
    ground.position.y = box.min.y - 0.001;
    setStyle(style);
    view("reset");
  }

  function setLight(intensity, degrees) {
    const a = THREE.MathUtils.degToRad(degrees);
    sun.intensity = intensity;
    sun.position.set(Math.sin(a) * 2, 3, Math.cos(a) * 2);
  }

  new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = container;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }).observe(container);

  setLight(1.4, 40);
  view("reset");
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

  return { load, view, setStyle, setLight, setShadows: (on) => { sun.castShadow = on; } };
}
