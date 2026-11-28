import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const el = (id) => document.getElementById(id);
const parts = ['cabinet', 'drawer', 'table', 'gripper'];
const gripperNames = ['gripper_base', 'gripper_link1', 'gripper_link2'];
const baselinePhases = ['接近', '夹紧', '尝试拉出', '松开／退回'];
const phases = {
  approach: '接近', engage: '尝试就位', pull: '尝试拉出', release: '卸载／退回',
  open_end: '开程结束', pick: '取物', handover: '交接', retreat: '交接后撤离／外侧接近',
  close: '推前板关程', close_end: '关程结束',
};

async function main() {
  const models = JSON.parse(el('model-data').textContent);
  const host = el('view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x263b49);
  const frame = new THREE.Group();
  frame.rotation.x = -Math.PI / 2; // MuJoCo Z-up → Three.js Y-up
  scene.add(frame);
  scene.add(new THREE.HemisphereLight(0xe0f2ff, 0x8d7d70, 2.0));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(-1, 2, -1);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xcbe9ff, 0.65);
  fill.position.set(1, 0.8, 1);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(36, 1, 0.002, 12);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.minDistance = 0.035;
  orbit.maxDistance = 4;
  orbit.zoomToCursor = true;
  const render = () => renderer.render(scene, camera);
  orbit.addEventListener('change', render);
  new ResizeObserver(() => {
    renderer.setSize(host.clientWidth, host.clientHeight, false);
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    render();
  }).observe(host);

  const loader = new GLTFLoader();
  for (const [key, model] of Object.entries(models)) {
    el('model').add(new Option(model.revision, key));
    if (!model.glb) {
      const { root, parts: sharedParts, moving } = models.new;
      Object.assign(model, { root, parts: sharedParts, moving });
      continue;
    }
    // Parse an ArrayBuffer directly so even the model loader needs no fetch or origin.
    const bytes = Uint8Array.from(atob(model.glb), (ch) => ch.charCodeAt(0));
    delete model.glb;
    const { scene: root } = await loader.parseAsync(bytes.buffer, '');
    model.root = root;
    model.parts = Object.fromEntries(parts.map((name) => [name, root.getObjectByName(name)]));
    model.moving = (model.animated ?? gripperNames).map((name) => root.getObjectByName(name));
    const handle = model.parts.drawer.getObjectByName('r1c1_handle');
    if (model.phases || key !== 'old') {
      handle.material.color.setHex(0x56b3ae);
      handle.material.opacity = 0.64;
      handle.material.depthWrite = false;
      handle.add(new THREE.LineSegments(new THREE.EdgesGeometry(handle.geometry),
        new THREE.LineBasicMaterial({ color: 0x389b99 })));
    } else {
      handle.material = new THREE.MeshStandardMaterial({ color: 0x238d8a, flatShading: true, roughness: 0.65 });
    }
    gripperNames.forEach((name) => {
      const mesh = root.getObjectByName(name);
      // STL triangles already encode the shape; flat shading preserves hard jaw edges.
      mesh.material = new THREE.MeshStandardMaterial({ color: 0x677789, flatShading: true, roughness: 0.62 });
    });
  }

  const slider = el('frame');
  let model;
  let animation = 0;
  function pause() {
    cancelAnimationFrame(animation);
    animation = 0;
    el('play').textContent = '播放';
  }
  function play() {
    if (animation) return pause();
    let index = slider.valueAsNumber;
    if (index === model.frames.length - 1) show(index = 0);
    const start = performance.now() - 1000 * model.frames[index][0];
    function tick(now) {
      let next = index;
      while (next + 1 < model.frames.length && 1000 * model.frames[next + 1][0] <= now - start) next++;
      if (next !== index) show(index = next);
      if (index === model.frames.length - 1) pause();
      else animation = requestAnimationFrame(tick);
    }
    el('play').textContent = '暂停';
    animation = requestAnimationFrame(tick);
  }
  function show(index) {
    slider.value = index;
    const [time, phase, travel, drawerOffset, gripperPoses] = model.frames[index];
    model.parts.drawer.position.fromArray(drawerOffset);
    model.moving.forEach((mesh, i) => {
      mesh.position.fromArray(gripperPoses[i]);
      mesh.quaternion.fromArray(gripperPoses[i], 3).normalize();
    });
    const name = model.phases?.[phase];
    const action = name === 'engage' && (model.opening === 'pinch' || model.opening === 'tab')
      ? '夹紧' : name ? phases[name] : baselinePhases[phase];
    const gaps = index === model.retreat ? model.retreat_clearance : null;
    const text = `${time.toFixed(2)} s · ${action} · 滑轨位移 ${travel.toFixed(2)} mm`
      + (gaps ? ` · 撤离最小净空：方块 ${gaps.cube.mm.toFixed(2)} / 斜片 ${gaps.handle.mm.toFixed(2)} / 上一排 ${gaps.upper_row.mm.toFixed(2)} mm` : '');
    el('readout').textContent = text;
    slider.setAttribute('aria-valuetext', text);
    render();
  }
  function changeModel() {
    pause();
    if (model) frame.remove(model.root);
    model = models[el('model').value];
    frame.add(model.root);
    for (const name of parts) model.parts[name].visible = el(name).checked;
    slider.max = model.frames.length - 1;
    el('pinch').disabled = model.pinch == null;
    el('pinch').textContent = { hook: '浅勾接触', tab: '拉片接触' }[model.opening] ?? '跳到夹紧';
    el('peak').hidden = model.peak == null;
    el('retreat').hidden = model.retreat == null;
    el('end').textContent = model.phases ? (model.residual == null ? '回放终点' : '关程终点') : '拉出结束';
    const [low, high] = model.limits;
    el('result').textContent = `MuJoCo ${model.mujoco} · ${model.revision} · 最终拉出 ${model.travel.toFixed(2)} mm`
      + `（目标 ${low}–${high} mm，${model.passed ? '通过开程验收' : '未通过开程验收'}）`;
    if (model.phases) {
      el('result').textContent += model.residual == null
        ? ' · 未执行关程'
        : ` · 关合余量 ${model.residual.toFixed(2)} mm`
          + `（${model.closed ? '通过推关验收' : model.close_replayed ? '未通过推关验收' : '关程中断'}）`;
    }
    if (model.tab_detection?.found) {
      const [y, z] = model.tab_detection.error_yz_mm;
      el('result').textContent += ` · RGB-D 定位误差 Y/Z ${y.toFixed(2)} / ${z.toFixed(2)} mm`;
    }
    show(0);
  }
  function view(closeUp) {
    const [x, y, z] = model.target;
    const currentX = x + model.frames[slider.valueAsNumber][3][0];
    const tabCloseUp = closeUp && model.opening === 'tab';
    orbit.target.set(closeUp ? currentX : x, z + (closeUp ? 0.023 : 0.14), -y + (closeUp ? 0 : 0.12));
    if (tabCloseUp) model.parts.drawer.getObjectByName('r1c1_tab_fin').getWorldPosition(orbit.target);
    const scale = Math.max(1, 1.2 / (host.clientWidth / host.clientHeight));
    // View the protruding fin from outside the wrist's swept volume, not through the gripper.
    const offset = tabCloseUp ? new THREE.Vector3(-0.095, 0.08, -0.18)
      : closeUp ? new THREE.Vector3(-0.125, 0.054, -0.073) : new THREE.Vector3(-0.57, 0.29, -0.41);
    camera.position.copy(orbit.target).addScaledVector(offset, scale);
    orbit.update();
    render();
  }
  el('model').addEventListener('change', () => { changeModel(); view(false); });
  for (const name of parts) el(name).addEventListener('change', () => {
    model.parts[name].visible = el(name).checked;
    render();
  });
  function jump(index) { pause(); show(index); }
  slider.addEventListener('input', () => jump(slider.valueAsNumber));
  el('play').addEventListener('click', play);
  el('pinch').addEventListener('click', () => { jump(model.pinch); view(true); });
  el('peak').addEventListener('click', () => jump(model.peak));
  el('retreat').addEventListener('click', () => {
    jump(model.retreat);
    const wrist = model.root.getObjectByName('wrist_camera_body').getWorldPosition(new THREE.Vector3());
    const cube = model.root.getObjectByName('red_block').getWorldPosition(new THREE.Vector3());
    orbit.target.copy(wrist).lerp(cube, 0.5);
    camera.position.copy(orbit.target).add(new THREE.Vector3(-0.16, 0.15, -0.17));
    orbit.update();
    render();
  });
  el('end').addEventListener('click', () => { jump(model.frames.length - 1); view(true); });
  el('overview').addEventListener('click', () => view(false));
  el('detail').addEventListener('click', () => view(true));
  changeModel();
  view(false);
  for (const id of ['model', 'parts', 'frame', 'play', 'peak', 'end', 'overview', 'detail']) el(id).disabled = false;
  el('status').textContent = '';
}

main().catch((error) => {
  console.error(error);
  el('status').textContent = '无法加载 3D 模型。请用启用了 WebGL 2 的浏览器打开这个 HTML。';
});
