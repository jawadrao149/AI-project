/* ============================================================
   scene.js — scroll-driven Three.js stadium
   Pitch, goal with a rippling net, football, stylized players,
   floodlights and confetti. Every value is damped for fluidity.
   Fails gracefully to a CSS fallback if WebGL or the CDN is absent.
   ============================================================ */

const CDNS = [
  "https://unpkg.com/three@0.160.0/build/three.module.js",
  "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "https://esm.sh/three@0.160.0",
];

const GOAL_X = 52.5;
const GOAL_HALF_W = 3.66;
const GOAL_H = 2.44;
const NET_DEPTH = 2.0;

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function hasWebGL() {
  try {
    const c = document.createElement("canvas");
    return Boolean(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl")));
  } catch {
    return false;
  }
}

async function loadThree() {
  for (const url of CDNS) {
    try {
      const mod = await import(/* webpackIgnore: true */ url);
      if (mod && mod.WebGLRenderer) return mod;
    } catch (err) {
      console.warn("[scene] three.js CDN failed:", url, err?.message || err);
    }
  }
  throw new Error("three.js unavailable");
}

/* ---------------- procedural textures ---------------- */

function makePitchTexture(THREE) {
  const W = 2048, H = 1280;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const g = cv.getContext("2d");

  const toU = (x) => ((x + 52.5) / 105) * W;
  const toV = (z) => ((z + 34) / 68) * H;
  const sx = W / 105;
  const sz = H / 68;

  // mown stripes
  const bands = 16;
  for (let i = 0; i < bands; i++) {
    g.fillStyle = i % 2 === 0 ? "#0f6d38" : "#0b5a2f";
    g.fillRect((i * W) / bands, 0, W / bands + 1, H);
  }
  // subtle depth gradient
  const grad = g.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, "rgba(56,189,248,0.10)");
  grad.addColorStop(0.5, "rgba(0,0,0,0)");
  grad.addColorStop(1, "rgba(0,0,0,0.25)");
  g.fillStyle = grad;
  g.fillRect(0, 0, W, H);

  // grass speckle
  for (let i = 0; i < 14000; i++) {
    const x = Math.random() * W, y = Math.random() * H;
    g.fillStyle = Math.random() > 0.5 ? "rgba(255,255,255,0.035)" : "rgba(0,0,0,0.06)";
    g.fillRect(x, y, 2 + Math.random() * 2, 1 + Math.random() * 2);
  }

  // markings
  g.strokeStyle = "rgba(236,244,255,0.9)";
  g.fillStyle = "rgba(236,244,255,0.9)";
  g.lineWidth = 0.13 * sx;
  g.lineJoin = "round";

  const rect = (x0, z0, x1, z1) => {
    g.strokeRect(toU(x0), toV(z0), (x1 - x0) * sx, (z1 - z0) * sz);
  };

  rect(-52.5, -34, 52.5, 34);            // boundary
  g.beginPath(); g.moveTo(toU(0), 0); g.lineTo(toU(0), H); g.stroke();  // halfway
  g.beginPath(); g.arc(toU(0), toV(0), 9.15 * sx, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.arc(toU(0), toV(0), 0.35 * sx, 0, Math.PI * 2); g.fill();

  for (const side of [-1, 1]) {
    const gx = side * 52.5;
    // penalty area
    rect(gx - side * 16.5, -20.16, gx, 20.16);
    // six-yard box
    rect(gx - side * 5.5, -9.16, gx, 9.16);
    // penalty spot
    g.beginPath(); g.arc(toU(gx - side * 11), toV(0), 0.3 * sx, 0, Math.PI * 2); g.fill();
    // penalty arc
    g.beginPath();
    g.arc(toU(gx - side * 11), toV(0), 9.15 * sx, side === 1 ? Math.PI * 0.68 : -Math.PI * 0.32, side === 1 ? Math.PI * 1.32 : Math.PI * 0.32);
    g.stroke();
  }

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function makeBallTexture(THREE) {
  const W = 1024, H = 512;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const g = cv.getContext("2d");
  const bg = g.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#ffffff");
  bg.addColorStop(1, "#dbe3ee");
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  const pentagon = (cx, cy, r, rot = 0) => {
    g.beginPath();
    for (let i = 0; i < 5; i++) {
      const a = rot + (i / 5) * Math.PI * 2 - Math.PI / 2;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
    }
    g.closePath();
    g.fillStyle = "#111827";
    g.fill();
  };

  // equatorial band of pentagons + pole caps
  const ys = [H * 0.5, H * 0.22, H * 0.78];
  ys.forEach((y, row) => {
    const cols = row === 0 ? 6 : 8;
    for (let i = 0; i < cols; i++) {
      const x = ((i + (row % 2) * 0.5) / cols) * W;
      pentagon(x, y, row === 0 ? 56 : 40, row * 0.4);
    }
  });
  pentagon(W * 0.25, 6, 42, 0.3);
  pentagon(W * 0.75, H - 6, 42, 0.9);

  // soft seam lines
  g.strokeStyle = "rgba(15,23,42,0.25)";
  g.lineWidth = 3;
  for (let i = 0; i < 6; i++) {
    const x = (i / 6) * W;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
  }

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  return tex;
}

function makeGlowTexture(THREE, color = "rgba(180,230,255,1)") {
  const S = 256;
  const cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const g = cv.getContext("2d");
  const grd = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  grd.addColorStop(0, color);
  grd.addColorStop(0.25, "rgba(150,220,255,0.55)");
  grd.addColorStop(1, "rgba(120,200,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, S, S);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeShadowTexture(THREE) {
  const S = 128;
  const cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const g = cv.getContext("2d");
  const grd = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  grd.addColorStop(0, "rgba(0,0,0,0.55)");
  grd.addColorStop(0.6, "rgba(0,0,0,0.22)");
  grd.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, S, S);
  return new THREE.CanvasTexture(cv);
}

/* ---------------- builders ---------------- */

function buildNet(THREE) {
  const group = new THREE.Group();
  const positions = [];
  const flex = [];

  const pushSeg = (x0, y0, z0, x1, y1, z1, f0, f1) => {
    positions.push(x0, y0, z0, x1, y1, z1);
    flex.push(f0, f1);
  };

  const edgeFlex = (z, y) => {
    // 0 at the frame edges, 1 in the middle of the net mouth
    const fz = 1 - Math.min(1, Math.abs(z) / GOAL_HALF_W);
    const fy = 1 - Math.min(1, Math.abs(y - GOAL_H * 0.5) / (GOAL_H * 0.5));
    return Math.max(0, Math.min(1, (0.35 + 0.65 * fz) * (0.3 + 0.7 * fy)));
  };

  const spacing = 0.42;

  // back net (plane at GOAL_X + NET_DEPTH)
  for (let z = -GOAL_HALF_W; z <= GOAL_HALF_W + 1e-6; z += spacing) {
    const steps = 6, yTop = GOAL_H;
    for (let i = 0; i < steps; i++) {
      const y0 = (i / steps) * yTop, y1 = ((i + 1) / steps) * yTop;
      pushSeg(GOAL_X + NET_DEPTH, y0, z, GOAL_X + NET_DEPTH, y1, z, edgeFlex(z, y0), edgeFlex(z, y1));
    }
  }
  for (let y = 0; y <= GOAL_H + 1e-6; y += spacing) {
    const steps = 20;
    for (let i = 0; i < steps; i++) {
      const z0 = -GOAL_HALF_W + (i / steps) * GOAL_HALF_W * 2;
      const z1 = -GOAL_HALF_W + ((i + 1) / steps) * GOAL_HALF_W * 2;
      pushSeg(GOAL_X + NET_DEPTH, y, z0, GOAL_X + NET_DEPTH, y, z1, edgeFlex(z0, y), edgeFlex(z1, y));
    }
  }

  // roof net (from crossbar back to the top of the back net)
  for (let z = -GOAL_HALF_W; z <= GOAL_HALF_W + 1e-6; z += spacing) {
    pushSeg(GOAL_X, GOAL_H, z, GOAL_X + NET_DEPTH, GOAL_H, z, edgeFlex(z, GOAL_H), edgeFlex(z, GOAL_H));
  }
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    const x = GOAL_X + t * NET_DEPTH;
    const y = GOAL_H - Math.sin(t * Math.PI) * 0.18;
    pushSeg(x, y, -GOAL_HALF_W, x, y, GOAL_HALF_W, 0.25, 0.25);
  }

  // side nets
  for (const z of [-GOAL_HALF_W, GOAL_HALF_W]) {
    for (let y = 0; y <= GOAL_H + 1e-6; y += spacing) {
      pushSeg(GOAL_X, y, z, GOAL_X + NET_DEPTH, y, z, 0.15, 0.15);
    }
    for (let x = GOAL_X; x <= GOAL_X + NET_DEPTH + 1e-6; x += spacing) {
      pushSeg(x, 0, z, x, GOAL_H, z, 0.2, 0.2);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  const mat = new THREE.LineBasicMaterial({ color: 0xdbeafe, transparent: true, opacity: 0.5 });
  const lines = new THREE.LineSegments(geo, mat);
  lines.frustumCulled = false;
  group.add(lines);

  return {
    group,
    update(impactT, strength) {
      const pos = geo.attributes.position;
      const arr = pos.array;
      const base = positions;
      if (impactT === null || impactT > 1.6) {
        for (let i = 0; i < arr.length; i += 3) {
          arr[i] = base[i];
        }
        pos.needsUpdate = true;
        return;
      }
      const decay = Math.exp(-3.2 * impactT);
      const amp = 0.95 * strength * decay;
      for (let i = 0, v = 0; i < arr.length; i += 3, v++) {
        const x = base[i], y = base[i + 1], z = base[i + 2];
        const w = flex[v];
        const dist = Math.hypot(y - 1.6, z - 0.6);
        const wave = Math.sin(5.5 * dist - 20 * impactT);
        const disp = amp * w * wave * Math.exp(-0.55 * dist);
        // only push the back/side netting outwards
        arr[i] = x + Math.max(-0.15, disp);
      }
      pos.needsUpdate = true;
    },
    reset() {
      const pos = geo.attributes.position;
      const arr = pos.array;
      for (let i = 0; i < arr.length; i += 3) arr[i] = positions[i];
      pos.needsUpdate = true;
    },
  };
}

function buildGoal(THREE, mats) {
  const group = new THREE.Group();
  const postGeo = new THREE.CylinderGeometry(0.09, 0.09, GOAL_H, 14);
  const barGeo = new THREE.CylinderGeometry(0.09, 0.09, GOAL_HALF_W * 2, 14);

  for (const z of [-GOAL_HALF_W, GOAL_HALF_W]) {
    const post = new THREE.Mesh(postGeo, mats.frame);
    post.position.set(GOAL_X, GOAL_H / 2, z);
    group.add(post);
  }
  const bar = new THREE.Mesh(barGeo, mats.frame);
  bar.rotation.x = Math.PI / 2;
  bar.position.set(GOAL_X, GOAL_H, 0);
  group.add(bar);

  // back frame
  const backPostGeo = new THREE.CylinderGeometry(0.05, 0.05, GOAL_H * 0.75, 10);
  for (const z of [-GOAL_HALF_W, GOAL_HALF_W]) {
    const bp = new THREE.Mesh(backPostGeo, mats.frameDim);
    bp.position.set(GOAL_X + NET_DEPTH, (GOAL_H * 0.75) / 2, z);
    group.add(bp);
    const topGeo = new THREE.CylinderGeometry(0.05, 0.05, NET_DEPTH, 10);
    const tp = new THREE.Mesh(topGeo, mats.frameDim);
    tp.rotation.z = Math.PI / 2;
    tp.position.set(GOAL_X + NET_DEPTH / 2, GOAL_H, z);
    group.add(tp);
    const ground = new THREE.Mesh(topGeo, mats.frameDim);
    ground.rotation.z = Math.PI / 2;
    ground.position.set(GOAL_X + NET_DEPTH / 2, 0.05, z);
    group.add(ground);
  }
  const backBar = new THREE.Mesh(barGeo, mats.frameDim);
  backBar.rotation.x = Math.PI / 2;
  backBar.position.set(GOAL_X + NET_DEPTH, GOAL_H * 0.75, 0);
  group.add(backBar);

  // they are part of the world
  return group;
}

function buildPlayer(THREE, opts) {
  const {
    jersey = 0xef4444,
    shorts = 0xf8fafc,
    skin = 0xc58c5a,
    hair = 0x1f2937,
    number = 9,
    height = 1.92,
  } = opts;

  const g = new THREE.Group();
  const scale = height / 1.9;

  const matJersey = new THREE.MeshStandardMaterial({ color: jersey, roughness: 0.62, metalness: 0.05 });
  const matShorts = new THREE.MeshStandardMaterial({ color: shorts, roughness: 0.7 });
  const matSkin = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.75 });
  const matHair = new THREE.MeshStandardMaterial({ color: hair, roughness: 0.9 });
  const matBoot = new THREE.MeshStandardMaterial({ color: 0x0b1220, roughness: 0.4, metalness: 0.3 });

  const body = new THREE.Group();
  g.add(body);

  // torso
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.27, 0.52, 6, 14), matJersey);
  torso.position.y = 1.12;
  body.add(torso);

  // shoulders
  const shoulders = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.4, 5, 12), matJersey);
  shoulders.rotation.z = Math.PI / 2;
  shoulders.position.y = 1.38;
  body.add(shoulders);

  // neck + head
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.18, 20, 16), matSkin);
  head.position.y = 1.66;
  body.add(head);
  const hairMesh = new THREE.Mesh(new THREE.SphereGeometry(0.185, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.55), matHair);
  hairMesh.position.y = 1.68;
  body.add(hairMesh);

  const hips = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.18, 4, 12), matShorts);
  hips.rotation.z = Math.PI / 2;
  hips.position.y = 0.86;
  body.add(hips);

  // legs with hip pivots
  const mkLimb = (radius, len, mat) => {
    const pivot = new THREE.Group();
    const limb = new THREE.Mesh(new THREE.CapsuleGeometry(radius, len, 4, 10), mat);
    limb.position.y = -(len / 2 + radius * 0.6);
    pivot.add(limb);
    return { pivot, limb };
  };

  const legL = mkLimb(0.095, 0.5, matSkin);
  const legR = mkLimb(0.095, 0.5, matSkin);
  legL.pivot.position.set(-0.13, 0.84, 0);
  legR.pivot.position.set(0.13, 0.84, 0);
  body.add(legL.pivot, legR.pivot);

  // socks
  for (const [pivot] of [[legL.pivot], [legR.pivot]]) {
    const sock = new THREE.Mesh(new THREE.CapsuleGeometry(0.1, 0.22, 4, 10), matJersey);
    sock.position.y = -0.5;
    pivot.add(sock);
    const boot = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.1, 0.3), matBoot);
    boot.position.set(0, -0.78, 0.07);
    pivot.add(boot);
  }

  // arms
  const armL = mkLimb(0.07, 0.38, matJersey);
  const armR = mkLimb(0.07, 0.38, matJersey);
  armL.pivot.position.set(-0.38, 1.4, 0);
  armR.pivot.position.set(0.38, 1.4, 0);
  armL.pivot.rotation.z = 0.16;
  armR.pivot.rotation.z = -0.16;
  body.add(armL.pivot, armR.pivot);

  // hands
  for (const p of [armL.pivot, armR.pivot]) {
    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.075, 12, 10), matSkin);
    hand.position.y = -(0.38 + 0.07);
    p.add(hand);
  }

  g.scale.setScalar(scale);
  g.traverse((o) => { if (o.isMesh) o.castShadow = false; });

  return {
    group: g,
    body,
    legL, legR, armL, armR, head,
    phase: Math.random() * Math.PI * 2,
  };
}

function buildBall(THREE, tex, radius) {
  const mat = new THREE.MeshPhysicalMaterial({
    map: tex,
    roughness: 0.32,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.25,
    sheen: 0.4,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 64, 48), mat);
  mesh.rotation.set(0.4, 0.8, 0.2);
  return mesh;
}

/* ---------------- main ---------------- */

async function boot() {
  const canvas = document.getElementById("scene");
  if (!canvas) return;
  if (!hasWebGL()) {
    document.body.classList.add("no-webgl");
    return;
  }

  let THREE;
  try {
    THREE = await loadThree();
  } catch (e) {
    console.warn("[scene] falling back to CSS scene:", e);
    document.body.classList.add("no-webgl");
    return;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
  } catch (e) {
    console.warn("[scene] WebGLRenderer failed:", e);
    document.body.classList.add("no-webgl");
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.8));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.setClearColor(0x05070f, 1);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x05070f, 0.0125);

  const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 600);
  camera.position.set(-16, 9, 26);

  /* ---------- lights ---------- */
  const hemi = new THREE.HemisphereLight(0x9dc6ff, 0x0a3b28, 0.9);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xffffff, 2.1);
  key.position.set(-20, 34, 18);
  scene.add(key);

  const rim = new THREE.DirectionalLight(0x38bdf8, 1.1);
  rim.position.set(40, 14, -30);
  scene.add(rim);

  const goalLight = new THREE.PointLight(0x34d399, 6, 26, 2);
  goalLight.position.set(GOAL_X - 2.2, 2.6, 0);
  scene.add(goalLight);

  /* ---------- stadium bowl ---------- */
  const crowdCv = document.createElement("canvas");
  crowdCv.width = 512; crowdCv.height = 256;
  {
    const g = crowdCv.getContext("2d");
    g.fillStyle = "#070b16";
    g.fillRect(0, 0, 512, 256);
    for (let i = 0; i < 5200; i++) {
      const x = Math.random() * 512, y = 96 + Math.random() * 160;
      const a = 0.06 + Math.random() * 0.16;
      g.fillStyle = Math.random() > 0.75 ? `rgba(56,189,248,${a})` : `rgba(226,232,240,${a * 0.7})`;
      g.fillRect(x, y, 1.6, 1.6);
    }
    const lg = g.createLinearGradient(0, 0, 0, 256);
    lg.addColorStop(0, "rgba(5,7,15,1)");
    lg.addColorStop(0.35, "rgba(5,7,15,0.15)");
    lg.addColorStop(1, "rgba(5,7,15,0.85)");
    g.fillStyle = lg;
    g.fillRect(0, 0, 512, 256);
  }
  const crowdTex = new THREE.CanvasTexture(crowdCv);
  crowdTex.colorSpace = THREE.SRGBColorSpace;
  const bowl = new THREE.Mesh(
    new THREE.CylinderGeometry(112, 128, 44, 64, 1, true),
    new THREE.MeshBasicMaterial({ map: crowdTex, side: THREE.BackSide, transparent: true, opacity: 0.9 })
  );
  bowl.position.set(10, 14, 0);
  scene.add(bowl);

  /* ---------- pitch ---------- */
  const pitchTex = makePitchTexture(THREE);
  const pitch = new THREE.Mesh(
    new THREE.PlaneGeometry(105, 68),
    new THREE.MeshStandardMaterial({ map: pitchTex, roughness: 0.95, metalness: 0.0 })
  );
  pitch.rotation.x = -Math.PI / 2;
  scene.add(pitch);

  // darker surround
  const surround = new THREE.Mesh(
    new THREE.PlaneGeometry(320, 320),
    new THREE.MeshBasicMaterial({ color: 0x040a14 })
  );
  surround.rotation.x = -Math.PI / 2;
  surround.position.y = -0.04;
  scene.add(surround);

  /* ---------- floodlights ---------- */
  const glowTex = makeGlowTexture(THREE);
  const towers = [
    [-86, 46, -62], [-86, 46, 62], [96, 46, -62], [96, 46, 62],
  ];
  for (const [x, y, z] of towers) {
    const tower = new THREE.Mesh(
      new THREE.CylinderGeometry(0.8, 1.2, y, 8),
      new THREE.MeshBasicMaterial({ color: 0x0b1526 })
    );
    tower.position.set(x, y / 2, z);
    scene.add(tower);

    const head = new THREE.Mesh(
      new THREE.BoxGeometry(10, 5, 1.2),
      new THREE.MeshBasicMaterial({ color: 0xdbeafe })
    );
    head.position.set(x, y, z);
    head.lookAt(GOAL_X / 2, 0, 0);
    scene.add(head);

    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glowTex, color: 0xbfe6ff, blending: THREE.AdditiveBlending,
      transparent: true, depthWrite: false, opacity: 0.75,
    }));
    sprite.scale.set(52, 52, 1);
    sprite.position.set(x, y, z);
    scene.add(sprite);

    const pl = new THREE.PointLight(0x9fd4ff, 1.6, 220, 2);
    pl.position.set(x, y, z);
    scene.add(pl);
  }

  /* ---------- goal, net ---------- */
  const mats = {
    frame: new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.35, metalness: 0.25, emissive: 0x1e293b, emissiveIntensity: 0.25 }),
    frameDim: new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.5, metalness: 0.2 }),
  };
  const goal = buildGoal(THREE, mats);
  scene.add(goal);
  const net = buildNet(THREE);
  scene.add(net.group);

  /* ---------- ball ---------- */
  const BALL_R = 0.42;
  const ball = buildBall(THREE, makeBallTexture(THREE), BALL_R);
  const ballHome = new THREE.Vector3(37.6, BALL_R, -1.8);
  ball.position.copy(ballHome);
  scene.add(ball);

  const shadowTex = makeShadowTexture(THREE);
  const ballShadow = new THREE.Mesh(
    new THREE.PlaneGeometry(1.9, 1.9),
    new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false, opacity: 0.8 })
  );
  ballShadow.rotation.x = -Math.PI / 2;
  scene.add(ballShadow);

  /* ---------- players ---------- */
  const HOME = 0x22d3ee, AWAY = 0xf43f5e;
  const players = [];
  const addPlayer = (opts, pos, rotY) => {
    const p = buildPlayer(THREE, opts);
    p.group.position.set(...pos);
    p.group.rotation.y = rotY;
    p.baseY = pos[1];
    scene.add(p.group);

    const sh = new THREE.Mesh(
      new THREE.PlaneGeometry(1.5, 1.5),
      new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false, opacity: 0.72 })
    );
    sh.rotation.x = -Math.PI / 2;
    sh.position.set(pos[0], 0.02, pos[2]);
    scene.add(sh);
    p.shadow = sh;
    players.push(p);
    return p;
  };

  // striker (home) — takes the shot
  const striker = addPlayer({ jersey: HOME, shorts: 0x0f172a, skin: 0x8d5524, hair: 0x111827 }, [36.6, 0, -0.6], Math.PI / 2);
  // supporting home midfielder
  addPlayer({ jersey: HOME, shorts: 0x0f172a, skin: 0xd2996e, hair: 0x3b2416 }, [28.5, 0, 8.5], Math.PI / 2 - 0.25);
  // away defenders
  addPlayer({ jersey: AWAY, shorts: 0x111827, skin: 0xe8b48f, hair: 0x111827 }, [45.4, 0, -4.4], -Math.PI / 2 + 0.4);
  addPlayer({ jersey: AWAY, shorts: 0x111827, skin: 0x7c4a26, hair: 0x0b1220 }, [46.6, 0, 4.2], -Math.PI / 2 - 0.35);
  // goalkeeper (away)
  const keeper = addPlayer({ jersey: 0xfbbf24, shorts: 0x111827, skin: 0xd2996e, hair: 0x111827 }, [51.1, 0, 0.2], -Math.PI / 2);

  /* ---------- dust motes ---------- */
  const DUST = 320;
  const dustGeo = new THREE.BufferGeometry();
  const dustPos = new Float32Array(DUST * 3);
  const dustSeed = new Float32Array(DUST);
  for (let i = 0; i < DUST; i++) {
    dustPos[i * 3] = -20 + Math.random() * 90;
    dustPos[i * 3 + 1] = 0.4 + Math.random() * 16;
    dustPos[i * 3 + 2] = -30 + Math.random() * 60;
    dustSeed[i] = Math.random() * Math.PI * 2;
  }
  dustGeo.setAttribute("position", new THREE.Float32BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(
    dustGeo,
    new THREE.PointsMaterial({
      map: glowTex, color: 0xbfe8ff, size: 0.62, transparent: true, opacity: 0.34,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    })
  );
  scene.add(dust);

  /* ---------- trail ---------- */
  const TRAIL_N = 26;
  const trailMat = new THREE.MeshBasicMaterial({ color: 0x8ef7d0, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending, depthWrite: false });
  const trail = new THREE.InstancedMesh(new THREE.SphereGeometry(BALL_R * 0.55, 12, 10), trailMat, TRAIL_N);
  trail.frustumCulled = false;
  const trailState = Array.from({ length: TRAIL_N }, () => ({ p: new THREE.Vector3(), life: 0 }));
  scene.add(trail);
  const dummy = new THREE.Object3D();
  // hide every instance until it is actually used
  dummy.position.set(0, -80, 0);
  dummy.scale.setScalar(0.0001);
  dummy.updateMatrix();
  for (let i = 0; i < TRAIL_N; i++) trail.setMatrixAt(i, dummy.matrix);
  trail.instanceMatrix.needsUpdate = true;

  /* ---------- confetti ---------- */
  const CONF_N = 260;
  const confGeo = new THREE.PlaneGeometry(0.11, 0.22);
  const confMat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.95, vertexColors: false });
  const confetti = new THREE.InstancedMesh(confGeo, confMat, CONF_N);
  confetti.frustumCulled = false;
  const confPalette = [
    new THREE.Color(0x34d399), new THREE.Color(0x38bdf8), new THREE.Color(0xfbbf24),
    new THREE.Color(0xfb7185), new THREE.Color(0xffffff), new THREE.Color(0xa78bfa),
  ];
  const confState = Array.from({ length: CONF_N }, (_, i) => ({
    p: new THREE.Vector3(0, -50, 0),
    v: new THREE.Vector3(),
    rot: new THREE.Euler(Math.random() * 6, Math.random() * 6, Math.random() * 6),
    spin: new THREE.Vector3((Math.random() - 0.5) * 9, (Math.random() - 0.5) * 9, (Math.random() - 0.5) * 9),
    life: 0,
    seed: Math.random(),
  }));
  for (let i = 0; i < CONF_N; i++) {
    confetti.setColorAt(i, confPalette[i % confPalette.length]);
  }
  if (confetti.instanceColor) confetti.instanceColor.needsUpdate = true;
  for (let i = 0; i < CONF_N; i++) confetti.setMatrixAt(i, dummy.matrix);
  confetti.instanceMatrix.needsUpdate = true;
  scene.add(confetti);

  let confettiActive = false;
  let confettiClock = 0;

  function burstConfetti() {
    if (reduceMotion) return;
    confettiActive = true;
    confettiClock = 0;
    for (const s of confState) {
      s.p.set(GOAL_X - 1.2 + Math.random() * 1.6, 1.4 + Math.random() * 1.4, (Math.random() - 0.5) * 5.6);
      s.v.set(-3 - Math.random() * 8, 2.5 + Math.random() * 7.5, (Math.random() - 0.5) * 7);
      s.life = 3.4 + Math.random() * 2.2;
    }
  }

  function updateConfetti(dt) {
    if (!confettiActive) return;
    confettiClock += dt;
    let alive = false;
    for (let i = 0; i < CONF_N; i++) {
      const s = confState[i];
      if (s.life <= 0) {
        dummy.position.set(0, -60, 0);
        dummy.scale.setScalar(0.0001);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        confetti.setMatrixAt(i, dummy.matrix);
        continue;
      }
      alive = true;
      s.life -= dt;
      s.v.y -= 7.2 * dt;
      s.v.multiplyScalar(1 - 0.9 * dt);
      s.p.addScaledVector(s.v, dt);
      if (s.p.y < 0.06) { s.p.y = 0.06; s.v.set(0, 0, 0); s.spin.set(0, 0, 0); }
      s.rot.x += s.spin.x * dt;
      s.rot.y += s.spin.y * dt;
      s.rot.z += s.spin.z * dt;
      dummy.position.copy(s.p);
      dummy.rotation.copy(s.rot);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      confetti.setMatrixAt(i, dummy.matrix);
    }
    confetti.instanceMatrix.needsUpdate = true;
    if (!alive) confettiActive = false;
  }

  /* ---------- scroll & state ---------- */
  const journey = document.getElementById("journey");
  const state = {
    rawP: 0,
    p: 0,
    px: 0,
    py: 0,
    pxT: 0,
    pyT: 0,
    shot: 0,          // seconds into the strike animation
    shotFired: false,
    impact: null,     // seconds since impact
    impactDone: false,
  };

  function readScroll() {
    const vh = window.innerHeight;
    if (!journey) { state.rawP = 0; return; }
    const rect = journey.getBoundingClientRect();
    const total = Math.max(1, rect.height - vh);
    state.rawP = Math.min(1, Math.max(0, -rect.top / total));
  }

  window.addEventListener("scroll", readScroll, { passive: true });
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    readScroll();
  }, { passive: true });

  window.addEventListener("pointermove", (e) => {
    state.pxT = (e.clientX / window.innerWidth) * 2 - 1;
    state.pyT = (e.clientY / window.innerHeight) * 2 - 1;
  }, { passive: true });

  readScroll();

  /* ---------- camera keyframes ---------- */
  // pos: camera position, look: look-at target
  const keys = [
    { p: 0.00, pos: [-17, 9.5, 27], look: [12, 1.2, 0] },
    { p: 0.16, pos: [-4, 5.4, 16], look: [26, 1.3, 0] },
    { p: 0.34, pos: [24, 2.9, 9.5], look: [38, 0.9, -1] },
    { p: 0.50, pos: [32.6, 2.0, 3.4], look: [46.5, 1.5, 0.1] },
    { p: 0.63, pos: [43, 2.3, 5.6], look: [52.5, 1.7, 0.4] },
    { p: 0.74, pos: [49, 2.6, 4.2], look: [53.4, 1.55, 0.2] },
    { p: 0.88, pos: [58, 5.4, 13], look: [49, 1.2, 0] },
    { p: 1.00, pos: [-12, 15, 36], look: [8, 0.8, 0] },
  ];

  const smoothstep = (t) => t * t * (3 - 2 * t);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  const camPos = new THREE.Vector3(-17, 9.5, 27);
  const camLook = new THREE.Vector3(12, 1.2, 0);
  const tmpPos = new THREE.Vector3();
  const tmpLook = new THREE.Vector3();

  function sampleKeys(p, outPos, outLook, t) {
    let a = keys[0], b = keys[keys.length - 1];
    for (let i = 0; i < keys.length - 1; i++) {
      if (p >= keys[i].p && p <= keys[i + 1].p) { a = keys[i]; b = keys[i + 1]; break; }
    }
    if (p <= keys[0].p) { a = keys[0]; b = keys[0]; }
    if (p >= keys[keys.length - 1].p) { a = keys[keys.length - 1]; b = a; }
    const span = Math.max(1e-6, b.p - a.p);
    const u = smoothstep(clamp01((p - a.p) / span));

    outPos.set(
      a.pos[0] + (b.pos[0] - a.pos[0]) * u,
      a.pos[1] + (b.pos[1] - a.pos[1]) * u,
      a.pos[2] + (b.pos[2] - a.pos[2]) * u
    );
    outLook.set(
      a.look[0] + (b.look[0] - a.look[0]) * u,
      a.look[1] + (b.look[1] - a.look[1]) * u,
      a.look[2] + (b.look[2] - a.look[2]) * u
    );

    // breathing drift
    if (!reduceMotion) {
      outPos.x += Math.sin(t * 0.32) * 0.55;
      outPos.y += Math.sin(t * 0.47 + 1.3) * 0.32;
      outLook.x += Math.sin(t * 0.21) * 0.6;
    }
    return { u };
  }

  /* ---------- shot choreography ---------- */
  const ballStart = new THREE.Vector3(37.6, BALL_R, -1.8);
  const ballKick = new THREE.Vector3(39.1, BALL_R, -1.55);
  const bezA = new THREE.Vector3(39.1, BALL_R, -1.55);
  const bezB = new THREE.Vector3(45.4, 1.35, -2.75);
  const bezC = new THREE.Vector3(51.1, 2.35, 1.55);
  const bezD = new THREE.Vector3(GOAL_X + 0.55, 1.62, 0.62); // inside the goal mouth

  const bezier = (t, out) => {
    const mt = 1 - t;
    const a = mt * mt * mt, b = 3 * mt * mt * t, c = 3 * mt * t * t, d = t * t * t;
    return out.set(
      a * bezA.x + b * bezB.x + c * bezC.x + d * bezD.x,
      a * bezA.y + b * bezB.y + c * bezC.y + d * bezD.y,
      a * bezA.z + b * bezB.z + c * bezC.z + d * bezD.z
    );
  };

  function resetShot() {
    state.shot = 0;
    state.shotFired = false;
    state.impact = null;
    state.impactDone = false;
    net.reset();
    audioFlag.impactPlayed = false;
  }

  function triggerImpact() {
    state.impact = 0;
    state.impactDone = true;
    burstConfetti();
    audioFlag.impact();
  }

  /* ---------- tiny web-audio thump (no asset needed) ---------- */
  const audioFlag = {
    ctx: null,
    impactPlayed: false,
    ensure() {
      if (this.ctx || reduceMotion) return;
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) this.ctx = new AC();
      } catch { /* ignore */ }
    },
    impact() {
      // opt-in only: browsers block autoplay; skip entirely unless user interacted
      if (!this.ctx || this.ctx.state !== "running" || this.impactPlayed) return;
      this.impactPlayed = true;
      const t = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(160, t);
      osc.frequency.exponentialRampToValueAtTime(52, t + 0.18);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.05, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.28);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(t);
      osc.stop(t + 0.3);
    },
  };
  window.addEventListener("pointerdown", () => audioFlag.ensure(), { once: true, passive: true });

  /* ---------- per-frame ---------- */
  const clock = new THREE.Clock();
  let elapsed = 0;
  let frameCount = 0;
  let lastPublish = 0;

  function animatePlayer(p, t, mode) {
    const bob = Math.sin(t * 2.1 + p.phase) * 0.018;
    p.body.position.y = bob;
    p.body.rotation.z = Math.sin(t * 1.4 + p.phase) * 0.035;
    const swing = Math.sin(t * 1.7 + p.phase) * 0.12;
    p.legL.pivot.rotation.x = swing;
    p.legR.pivot.rotation.x = -swing;
    p.armL.pivot.rotation.x = -swing * 0.7;
    p.armR.pivot.rotation.x = swing * 0.7;

    if (mode === "ready" && !reduceMotion) {
      // slight crouch and focus toward the ball
      p.body.rotation.x = 0.12 + Math.sin(t * 2.4 + p.phase) * 0.03;
      p.legL.pivot.rotation.x = 0.2 + Math.sin(t * 2.6 + p.phase) * 0.06;
      p.legR.pivot.rotation.x = -0.2 - Math.sin(t * 2.6 + p.phase) * 0.06;
    }
    if (mode === "celebrate" && !reduceMotion) {
      const jump = Math.abs(Math.sin(t * 6.2 + p.phase)) * 0.42;
      p.group.position.y = p.baseY + jump * (p === keeper ? 0.4 : 1);
      p.armL.pivot.rotation.z = 2.45 + Math.sin(t * 8 + p.phase) * 0.18;
      p.armR.pivot.rotation.z = -2.45 - Math.sin(t * 8 + p.phase) * 0.18;
      p.body.rotation.x = -0.08;
    } else {
      p.group.position.y = p.baseY;
      p.armL.pivot.rotation.z = 0.16;
      p.armR.pivot.rotation.z = -0.16;
      p.body.rotation.x = 0;
    }
  }

  function tick() {
    const dt = Math.min(0.05, clock.getDelta());
    elapsed += dt;
    frameCount++;

    // damped scroll progress
    const k = reduceMotion ? 1 : 1 - Math.exp(-6.5 * dt);
    state.p += (state.rawP - state.p) * k;
    state.px += (state.pxT - state.px) * (1 - Math.exp(-4 * dt));
    state.py += (state.pyT - state.py) * (1 - Math.exp(-4 * dt));

    // publish progress for the captions (throttled)
    if (performance.now() - lastPublish > 60) {
      window.dispatchEvent(new CustomEvent("scene:progress", { detail: { p: state.p } }));
      lastPublish = performance.now();
    }

    /* --- shot state machine --- */
    const p = state.p;
    const kickThreshold = 0.5;
    if (p >= kickThreshold && !state.shotFired) {
      state.shotFired = true;
      state.shot = 0;
    }
    if (p < kickThreshold - 0.08 && state.shotFired) {
      resetShot();
    }

    if (state.shotFired && !state.impactDone) {
      state.shot += dt;
      if (state.shot >= 1.05) triggerImpact();
    }
    if (state.impact !== null) {
      state.impact += dt;
      if (state.impact > 2.4) state.impact = null;
    }

    /* --- ball --- */
    const flightDur = 1.05;
    if (!state.shotFired) {
      // resting / nudging toward the striker's foot
      const idle = 0.5 + 0.5 * Math.sin(elapsed * 1.1);
      ball.position.lerpVectors(ballHome, ballKick, idle * 0.35);
      ball.rotation.y += dt * 0.22;
      ball.rotation.x += dt * 0.08;
    } else if (!state.impactDone) {
      const tRaw = clamp01(state.shot / flightDur);
      // ease-out so it visibly accelerates then slows
      const t = 1 - Math.pow(1 - tRaw, 1.65);
      bezier(t, ball.position);
      ball.rotation.z -= dt * 14;
      ball.rotation.x -= dt * 5.5;
      // trail
      const slot = trailState[(frameCount % TRAIL_N)];
      slot.p.copy(ball.position);
      slot.life = 1;
    } else {
      // settle inside the net after impact
      const settle = clamp01((state.impact ?? 99) / 1.4);
      ball.position.x = bezD.x + settle * 0.55;
      ball.position.y = Math.max(BALL_R, bezD.y - settle * (bezD.y - BALL_R) * 0.95 - Math.abs(Math.sin(settle * Math.PI * 2.2)) * 0.12 * (1 - settle));
      ball.position.z = bezD.z + settle * 0.35;
      ball.rotation.z -= dt * 2.5 * (1 - settle);
      ball.rotation.x -= dt * 1.5;
    }

    // ball shadow
    const h = Math.max(0, ball.position.y - BALL_R);
    ballShadow.position.set(ball.position.x, 0.03, ball.position.z);
    const sc = 1 + h * 0.45;
    ballShadow.scale.set(sc, sc, 1);
    ballShadow.material.opacity = Math.max(0.12, 0.8 - h * 0.22);

    // trail decay
    for (let i = 0; i < TRAIL_N; i++) {
      const s = trailState[i];
      const grow = s.life > 0 ? 1 : 0;
      s.life = Math.max(0, s.life - dt * 2.6);
      dummy.position.copy(s.p);
      const scale = grow * s.life * 0.95;
      dummy.scale.setScalar(scale);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      trail.setMatrixAt(i, dummy.matrix);
    }
    trail.instanceMatrix.needsUpdate = true;
    trailMat.opacity = 0.42;

    // net
    if (state.impact !== null) {
      net.update(state.impact, 1);
    } else if (state.impactDone && state.impact === null) {
      net.update(2, 1);
    }

    // goal light pulse at impact
    const pulse = state.impact !== null ? Math.exp(-2.4 * state.impact) : 0;
    goalLight.intensity = 4.5 + pulse * 22;
    goalLight.color.setHex(pulse > 0.2 ? 0x86efac : 0x34d399);

    /* --- players --- */
    const celebrating = state.impactDone && state.impact !== null && state.impact < 2.2;
    for (const pl of players) {
      let mode = "idle";
      if (celebrating) mode = "celebrate";
      else if (pl === striker || pl === keeper) mode = "ready";
      animatePlayer(pl, elapsed, mode);
    }

    // striker's kicking leg
    if (state.shotFired && !state.impactDone) {
      const s = clamp01(state.shot / flightDur);
      const swing = Math.sin(clamp01(s * 1.9) * Math.PI) ;
      striker.legR.pivot.rotation.x = -1.5 * swing + 0.25;
      striker.body.rotation.x = 0.18 * swing;
      striker.armL.pivot.rotation.z = 0.16 + swing * 0.7;
      striker.armR.pivot.rotation.z = -0.16 - swing * 0.5;
    } else if (celebrating) {
      striker.legR.pivot.rotation.x = 0;
      striker.armL.pivot.rotation.z = 2.5;
      striker.armR.pivot.rotation.z = -2.5;
    }

    // keeper dive at impact
    if (celebrating || (state.shotFired && !state.impactDone)) {
      const dive = state.impactDone ? Math.min(1, (state.impact || 0) / 0.35) : clamp01(state.shot / flightDur);
      keeper.group.rotation.z = -dive * 0.55;
      keeper.group.position.x = 51.1 + dive * 0.35;
      keeper.armL.pivot.rotation.z = 0.16 + dive * 1.9;
      keeper.armR.pivot.rotation.z = -0.16 - dive * 0.6;
    } else {
      keeper.group.rotation.z = 0;
      keeper.group.position.x = 51.1;
    }

    /* --- confetti --- */
    updateConfetti(dt);

    /* --- dust drift --- */
    if (!reduceMotion) {
      const dp = dustGeo.attributes.position;
      const arr = dp.array;
      for (let i = 0; i < DUST; i++) {
        const y = i * 3 + 1;
        arr[y] += Math.sin(elapsed * 0.5 + dustSeed[i]) * dt * 0.12;
        arr[i * 3] += Math.cos(elapsed * 0.3 + dustSeed[i]) * dt * 0.1;
        if (arr[y] < 0.2) arr[y] = 16;
      }
      dp.needsUpdate = true;
    }

    /* --- camera --- */
    sampleKeys(state.p, tmpPos, tmpLook, elapsed);
    const nx = state.px, ny = state.py;
    tmpPos.x += nx * 1.2;
    tmpPos.y += -ny * 0.7;
    tmpLook.x += nx * 0.5;
    tmpLook.y += -ny * 0.35;

    const camK = 1 - Math.exp(-5.5 * dt);
    camPos.lerp(tmpPos, camK);
    camLook.lerp(tmpLook, camK);
    camera.position.copy(camPos);
    camera.lookAt(camLook);

    renderer.render(scene, camera);
  }

  // initial fast-forward so the first frame is already framed
  state.p = state.rawP;
  sampleKeys(state.p, tmpPos, tmpLook, 0);
  camPos.copy(tmpPos);
  camLook.copy(tmpLook);
  camera.position.copy(camPos);
  camera.lookAt(camLook);
  renderer.render(scene, camera);

  const loop = () => {
    if (!document.hidden) tick();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);

  window.__sceneReady = true;
  document.body.classList.add("scene-ready");
}

boot().catch((err) => {
  console.warn("[scene] boot error, using CSS fallback:", err);
  document.body.classList.add("no-webgl");
});
