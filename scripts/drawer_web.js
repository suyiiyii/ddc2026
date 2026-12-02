import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const el = (id) => document.getElementById(id);
const parts = ['cabinet', 'drawer', 'table', 'base', 'arm'];
const fixedViews = {
  front: [-1.45, 0, 0], // from world -X: same direction the cabinet faces
  side: [0, 0, 1.45],   // from world -Y
  top: [0, 1.65, 0.00001], // keep world +X to the right
  overview: [-0.82, 0.54, -0.76],
};
const phases = {
  approach: '接近', engage: '尝试就位', pull: '尝试拉出', release: '卸载／退回',
  open_end: '开程结束', pick: '取物', handover: '交接', retreat: '交接后撤离／外侧接近',
  close: '推前板关程', close_end: '关程结束',
  manual_close: '人工关抽屉（仿真）', manual_close_end: '人工关合结束（仿真）',
};

const mm = (m, digits = 0) => (1000 * m).toFixed(digits);

function mountingGuide({ center, forward, cabinet, cabinet_width, table_top, footprint, front_bottom_z }) {
  const z = table_top + 0.003; // above the tabletop only for display
  const [x, y] = center;
  const [front, middle] = cabinet;
  const segments = [
    x, y, z, front, y, z,
    front, middle - cabinet_width / 2, z, front, middle + cabinet_width / 2, z,
  ];
  const guide = new THREE.LineSegments(
    new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(segments, 3)),
    new THREE.LineBasicMaterial({ color: 0x52ecdf }),
  );
  const yaw = Math.atan2(forward[1], forward[0]) * 180 / Math.PI;
  el('mount-coordinates').textContent =
    `安装面中心（世界 XYZ）(${center.map(m => mm(m)).join(', ')}) mm，偏航 ${yaw.toFixed(0)}°，+X 朝柜；`
    + `台面 Z = ${mm(table_top)} mm，底座网格外包络 X × Y × Z：${footprint.map(m => mm(m, 1)).join(' × ')} mm。`;
  el('mount-offsets').textContent =
    `从底座到闭合柜前板：沿 +X ${mm(front - x)} mm，柜宽中线相对底座 ΔY = ${mm(middle - y)} mm，`
    + `柜底 ΔZ = ${mm(cabinet[2] - center[2])} mm；r1c1 前板下缘比底座安装面高 ${mm(front_bottom_z - center[2], 2)} mm。`;
  return guide;
}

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
  async function loadModel(base64) {
    // Parse an ArrayBuffer directly; even the model loader needs no fetch or origin.
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return (await loader.parseAsync(bytes.buffer, '')).scene;
  }
  // All replays use the same robot mesh; only one set of transforms is shown at a time.
  const robot = await loadModel(models.new.armGlb);
  delete models.new.armGlb;
  const base = robot.getObjectByName('base');
  const arm = robot.getObjectByName('arm');
  arm.traverse(mesh => {
    if (!mesh.isMesh) return;
    mesh.material = new THREE.MeshStandardMaterial({
      color: mesh.name === 'wrist_camera_body' ? 0x333840 : 0x8196aa,
      flatShading: true, roughness: 0.62,
    });
  });
  frame.add(robot);
  let guide;
  for (const [key, model] of Object.entries(models)) {
    el('model').add(new Option(model.revision, key));
    if (model.glb) {
      const root = model.root = await loadModel(model.glb);
      delete model.glb;
      model.parts = Object.fromEntries(['cabinet', 'drawer', 'table'].map(name => [name, root.getObjectByName(name)]));
      for (const id of Object.keys(model.cells ?? { r1c1: null })) {
        const handle = model.parts.drawer.getObjectByName(`${id}_handle`);
        handle.material.color.setHex(0x56b3ae);
        handle.material.opacity = 0.64;
        handle.material.depthWrite = false;
        handle.add(new THREE.LineSegments(new THREE.EdgesGeometry(handle.geometry),
          new THREE.LineBasicMaterial({ color: 0x389b99 })));
      }
    } else {
      const { root, parts: sharedParts } = models.new;
      Object.assign(model, { root, parts: sharedParts });
    }
    model.moving = model.animated.map(name => robot.getObjectByName(name) ?? model.root.getObjectByName(name));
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
    const [time, phase, travel, drawerOffset, poses, cell] = model.frames[index];
    if (model.cells) model.sliders.forEach((drawer, i) => { drawer.position.x = drawerOffset[i]; });
    else model.parts.drawer.position.fromArray(drawerOffset);
    model.moving.forEach((mesh, i) => {
      mesh.position.fromArray(poses[i]);
      mesh.quaternion.fromArray(poses[i], 3).normalize();
    });
    const name = model.phases[phase];
    const action = name === 'engage' && (model.opening === 'pinch' || model.opening === 'tab')
      ? '夹紧' : phases[name];
    const gaps = index === model.retreat ? model.retreat_clearance : null;
    const text = `${time.toFixed(2)} s · ${cell ? `${cell} · ` : ''}${action} · 滑轨位移 ${travel.toFixed(2)} mm`
      + (gaps ? ` · 撤离最小净空：方块 ${gaps.cube.mm.toFixed(2)} / 斜片 ${gaps.handle.mm.toFixed(2)} / 上一排 ${gaps.upper_row.mm.toFixed(2)} mm` : '');
    el('readout').textContent = text;
    slider.setAttribute('aria-valuetext', text);
    render();
  }
  function setVisibility() {
    const cabinet = el('cabinet').checked;
    model.parts.cabinet.visible = cabinet;
    model.parts.drawer.visible = cabinet && el('drawer').checked;
    el('drawer').disabled = !cabinet;
    model.parts.table.visible = el('table').checked;
    base.visible = el('base').checked;
    arm.visible = el('arm').checked;
    guide.visible = base.visible && cabinet;
  }
  function changeModel() {
    pause();
    if (model) frame.remove(model.root);
    model = models[el('model').value];
    frame.add(model.root);
    if (guide) {
      frame.remove(guide);
      guide.geometry.dispose();
      guide.material.dispose();
    }
    guide = mountingGuide(model.mounting);
    frame.add(guide);
    setVisibility();
    slider.max = model.frames.length - 1;
    const jumps = el('cell-jumps');
    jumps.replaceChildren();
    jumps.hidden = !model.cells;
    el('pinch').hidden = Boolean(model.cells);
    if (model.cells) {
      model.sliders = (model.drawer_ids ?? Object.keys(model.cells)).map(id => model.parts.drawer.getObjectByName(id));
      for (const [id, { start }] of Object.entries(model.cells)) {
        const button = document.createElement('button');
        button.textContent = id;
        button.addEventListener('click', () => jump(start));
        jumps.append(button);
      }
      el('peak').hidden = el('retreat').hidden = true;
      el('end').textContent = '回放终点';
      el('result').textContent = `MuJoCo ${model.mujoco} · ${model.revision} · 拉出 / 关后余量：`
        + Object.entries(model.cells).map(([id, { travel, residual, manual }]) =>
          ` ${id}${manual ? '（人工关）' : ''} ${travel.toFixed(2)} / ${residual.toFixed(2)} mm`).join('；');
      show(0);
      return;
    }
    el('pinch').disabled = model.pinch == null;
    el('pinch').textContent = { hook: '浅勾接触', tab: '拉片接触' }[model.opening] ?? '跳到夹紧';
    el('peak').hidden = model.peak == null;
    el('retreat').hidden = model.retreat == null;
    el('end').textContent = model.residual == null ? '回放终点' : '关程终点';
    const [low, high] = model.limits;
    el('result').textContent = `MuJoCo ${model.mujoco} · ${model.revision} · 最终拉出 ${model.travel.toFixed(2)} mm`
      + `（目标 ${low}–${high} mm，${model.passed ? '通过开程验收' : '未通过开程验收'}）`;
    el('result').textContent += model.residual == null
      ? ' · 未执行关程'
      : ` · 关合余量 ${model.residual.toFixed(2)} mm`
        + `（${model.closed ? '通过推关验收' : model.close_replayed ? '未通过推关验收' : '关程中断'}）`;
    if (model.tab_detection?.found) {
      const [y, z] = model.tab_detection.error_yz_mm;
      el('result').textContent += ` · RGB-D 定位误差 Y/Z ${y.toFixed(2)} / ${z.toFixed(2)} mm`;
    }
    show(0);
  }
  function view(preset) {
    const closeUp = preset === 'detail';
    const scale = Math.max(1, 1.15 / (host.clientWidth / host.clientHeight));
    if (!closeUp) {
      const { center, cabinet } = model.mounting;
      orbit.target.set((center[0] + cabinet[0]) / 2, 0.25, -cabinet[1]);
      camera.position.copy(orbit.target).addScaledVector(new THREE.Vector3(...fixedViews[preset]), scale);
      orbit.update();
      render();
      return;
    }
    const [, , , drawerOffset, , cell = 'r1c1'] = model.frames[slider.valueAsNumber];
    const tabCloseUp = model.opening === 'tab';
    if (tabCloseUp) model.parts.drawer.getObjectByName(`${cell}_tab_fin`).getWorldPosition(orbit.target);
    else {
      const [x, y, z] = model.target;
      orbit.target.set(x + drawerOffset[0], z + 0.023, -y);
    }
    // The preset cameras use world axes; detail follows the moving tab.
    // View the protruding fin from outside the wrist's swept volume, not through the gripper.
    const offset = tabCloseUp ? new THREE.Vector3(-0.095, 0.08, -0.18)
      : new THREE.Vector3(-0.125, 0.054, -0.073);
    camera.position.copy(orbit.target).addScaledVector(offset, scale);
    orbit.update();
    render();
  }
  el('model').addEventListener('change', () => { changeModel(); view('overview'); });
  for (const name of parts) el(name).addEventListener('change', () => { setVisibility(); render(); });
  for (const name of [...Object.keys(fixedViews), 'detail']) el(name).addEventListener('click', () => view(name));
  function jump(index) { pause(); show(index); }
  slider.addEventListener('input', () => jump(slider.valueAsNumber));
  el('play').addEventListener('click', play);
  el('pinch').addEventListener('click', () => { jump(model.pinch); view('detail'); });
  el('peak').addEventListener('click', () => jump(model.peak));
  el('retreat').addEventListener('click', () => {
    jump(model.retreat);
    const wrist = robot.getObjectByName('wrist_camera_body').getWorldPosition(new THREE.Vector3());
    const cube = model.root.getObjectByName('red_block').getWorldPosition(new THREE.Vector3());
    orbit.target.copy(wrist).lerp(cube, 0.5);
    camera.position.copy(orbit.target).add(new THREE.Vector3(-0.16, 0.15, -0.17));
    orbit.update();
    render();
  });
  el('end').addEventListener('click', () => { jump(model.frames.length - 1); view('detail'); });
  changeModel();
  view('overview');
  for (const id of ['model', 'parts', 'camera', 'frame', 'play', 'peak', 'end']) el(id).disabled = false;
  el('status').textContent = '';
}

main().catch((error) => {
  console.error(error);
  el('status').textContent = '无法加载 3D 模型。请用启用了 WebGL 2 的浏览器打开这个 HTML。';
});
