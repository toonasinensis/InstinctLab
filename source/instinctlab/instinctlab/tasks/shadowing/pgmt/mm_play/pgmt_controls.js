"use strict";

const $ = id => document.getElementById(id);
const canvas = $("terrain_map");
const ctx = canvas.getContext("2d");
const mapLayer = document.createElement("canvas");
mapLayer.width = canvas.width;
mapLayer.height = canvas.height;
const mapCtx = mapLayer.getContext("2d");
const plotLeft = 50, plotTop = 12, plotSize = 400;
const buttons = ["pause", "reset", "ghost", "scan", "lidar_points", "velocity_correction"];
const modeButtons = document.querySelectorAll("#scan_mode [data-mode]");
const modeHelp = {
  real: "策略使用当前来源的高程图。",
  flat: "输入策略的高程图全部置零。",
  off: "策略的地形编码置零。",
  shuffled: "打乱高程点的空间顺序后输入策略。",
};
let catalog, preview, state, revision, pendingScene, pendingTimer;
let heightRequest;
let previewRequest = 0;
const between = (value, [low, high]) => Math.max(low, Math.min(high, value));
const fraction = (value, [low, high]) => (value - low) / (high - low);
const interpolate = (t, [low, high]) => low + t * (high - low);

function feedback(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}

async function get(path, payload) {
  const options = payload && {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  if (response.status === 204) return;
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `请求失败（${response.status}）`);
  return result;
}

function spawnLabels(terrain) {
  return {
    spiral_staircase: catalog.staircase_stops,
    escalator: catalog.escalator_stops,
  }[terrain];
}

function selectors(terrain, level) {
  const fixed = catalog.fixed_levels.includes(terrain);
  $("terrain_select").value = terrain;
  const stops = spawnLabels(terrain);
  const labels = stops || catalog.levels.map(n => `L${n}`);
  $("level_select").replaceChildren(...labels.map((label, n) => new Option(label, n)));
  document.querySelector('label[for="level_select"]').textContent = stops ? "起点" : "难度";
  $("level_select").value = fixed ? 0 : level;
  $("level_select").disabled = fixed;
}

function project(x, y) {
  return [
    plotLeft + plotSize * fraction(x, preview.bounds[0]),
    plotTop + plotSize * (1 - fraction(y, preview.bounds[1])),
  ];
}

function drawMap() {
  if ($("spawn_heading").validity.valid) $("heading_slider").value = $("spawn_heading").value;
  if (!preview) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(mapLayer, 0, 0);
  function marker(x, y, heading, color) {
    if (![x, y, heading].every(Number.isFinite)) return;
    const [px, py] = project(x, y);
    const angle = heading * Math.PI / 180;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + 17 * Math.cos(angle), py - 17 * Math.sin(angle));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, 2 * Math.PI);
    ctx.fill();
  }

  const {terrain, level} = preview;
  if (state?.scene.terrain === terrain && state.scene.level === level) {
    marker(state.root_pos[0], state.root_pos[1], state.root_heading_deg, "#71e0ca");
  }
  const x = Number($("spawn_x").value), y = Number($("spawn_y").value);
  marker(x, y, Number($("spawn_heading").value), "#ffcd75");
  if (between(x, preview.spawn_bounds[0]) === x && between(y, preview.spawn_bounds[1]) === y) {
    const last = preview.heights.length - 1;
    const col = Math.round(last * fraction(x, preview.bounds[0]));
    const row = Math.round(last * fraction(y, preview.bounds[1]));
    $("map_height").textContent = `出生点 (${x.toFixed(2)}, ${y.toFixed(2)}) m · 地面 Z ≈ ${preview.heights[row][col].toFixed(2)} m`;
  } else {
    $("map_height").textContent = "出生点超出场地范围。";
  }
}

function setPosition(x, y) {
  $("spawn_x").value = between(Number(x.toFixed(3)), preview.spawn_bounds[0]);
  $("spawn_y").value = between(Number(y.toFixed(3)), preview.spawn_bounds[1]);
  drawMap();
}

function sceneBusy(busy) {
  for (const id of ["terrain_select", "spawn_x", "spawn_y", "spawn_heading", "heading_slider", "map_center"]) {
    $(id).disabled = Boolean(pendingScene);
  }
  const terrain = $("terrain_select").value;
  $("level_select").disabled = Boolean(pendingScene) || catalog.fixed_levels.includes(terrain);
  for (const id of ["apply_play", "apply_pause"]) $(id).disabled = busy || !preview;
}

async function updatePreview(useStart = false) {
  const request = ++previewRequest;
  const terrain = $("terrain_select").value;
  const level = $("level_select").value;
  preview = null;
  sceneBusy(true);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  try {
    const data = await get(`/preview?terrain=${encodeURIComponent(terrain)}&level=${level}`);
    if (request !== previewRequest) return;
    preview = data;
    const n = data.heights.length;
    const tile = plotSize / n;
    const elevations = data.heights.flat();
    const low = Math.min(...elevations);
    const span = Math.max(0.01, Math.max(...elevations) - low);
    mapCtx.clearRect(0, 0, canvas.width, canvas.height);
    for (const [row, heights] of data.heights.entries()) {
      for (const [col, height] of heights.entries()) {
        const t = (height - low) / span;
        mapCtx.fillStyle = `rgb(${32 + 90 * t}, ${60 + 105 * t}, ${83 + 78 * t})`;
        mapCtx.fillRect(plotLeft + col * tile, plotTop + (n - 1 - row) * tile, tile + .25, tile + .25);
      }
    }
    mapCtx.strokeStyle = "#90b4cf44";
    mapCtx.fillStyle = "#b6c9d9";
    mapCtx.font = "12px sans-serif";
    for (const t of [0, .25, .5, .75, 1]) {
      const x = interpolate(t, data.bounds[0]), y = interpolate(t, data.bounds[1]);
      const [px, py] = project(x, y);
      mapCtx.beginPath();
      mapCtx.moveTo(px, plotTop);
      mapCtx.lineTo(px, plotTop + plotSize);
      mapCtx.moveTo(plotLeft, py);
      mapCtx.lineTo(plotLeft + plotSize, py);
      mapCtx.stroke();
      if (t === 0 || t === .5 || t === 1) {
        mapCtx.fillText(Number(x.toFixed(2)), px - 7, 434);
        mapCtx.fillText(Number(y.toFixed(2)), 8, py + 4);
      }
    }
    mapCtx.fillText("X / m →", 386, 448);
    mapCtx.fillText("Y / m", 0, 12);
    for (const [i, id] of ["spawn_x", "spawn_y"].entries()) {
      [$(id).min, $(id).max] = data.spawn_bounds[i];
    }
    if (useStart === true) {
      setPosition(...data.center);
      $("spawn_heading").value = data.heading_deg ?? 0;
    } else if (["spawn_x", "spawn_y"].some((id, i) => between($(id).valueAsNumber, data.spawn_bounds[i]) !== $(id).valueAsNumber)) {
      setPosition(...data.center);
    }
    drawMap();
    sceneBusy(Boolean(pendingScene));
  } catch (error) {
    if (request === previewRequest) feedback("scene_feedback", error.message, true);
  }
}

async function control(command) {
  try {
    await get("/control", {command});
  } catch (error) {
    feedback("status", error.message, true);
  }
}

$("scene_form").addEventListener("submit", async event => {
  event.preventDefault();
  if (pendingScene) return;
  const settings = {
    terrain: $("terrain_select").value,
    level: Number($("level_select").value),
    x: $("spawn_x").valueAsNumber,
    y: $("spawn_y").valueAsNumber,
    heading_deg: $("spawn_heading").valueAsNumber,
    paused: event.submitter?.id === "apply_pause",
  };
  pendingScene = "sending";
  sceneBusy(true);
  feedback("scene_feedback", "正在加载场景…");
  try {
    pendingScene = (await get("/control", {command: "scene", settings})).request_id;
  } catch (error) {
    pendingScene = null;
    sceneBusy(false);
    feedback("scene_feedback", error.message, true);
  }
});

$("timer_form").addEventListener("submit", async event => {
  event.preventDefault();
  if (pendingTimer) return;
  pendingTimer = "sending";
  $("apply_reset_time").disabled = true;
  try {
    pendingTimer = (await get("/control", {command: "reset_time", seconds: $("reset_seconds").valueAsNumber})).request_id;
  } catch (error) {
    pendingTimer = null;
    $("apply_reset_time").disabled = false;
    feedback("timer_feedback", error.message, true);
  }
});

$("terrain_select").addEventListener("change", () => {
  const terrain = $("terrain_select").value;
  selectors(terrain, spawnLabels(terrain) ? 0 : $("level_select").value);
  if (catalog.stair_courses.includes(terrain)) {
    for (const id of ["spawn_x", "spawn_y", "spawn_heading"]) $(id).value = 0;
  }
  updatePreview(Boolean(spawnLabels(terrain)));
});
$("level_select").addEventListener("change", () => updatePreview(Boolean(spawnLabels($("terrain_select").value))));
for (const id of ["spawn_x", "spawn_y", "spawn_heading"]) $(id).addEventListener("input", drawMap);
$("heading_slider").addEventListener("input", event => {
  $("spawn_heading").value = event.target.value;
  drawMap();
});
$("map_center").addEventListener("click", () => {
  if (preview) setPosition(...preview.center);
});
function pickPosition(event) {
  if (!preview || pendingScene) return;
  const bounds = canvas.getBoundingClientRect();
  const px = (event.clientX - bounds.left) * canvas.width / bounds.width;
  const py = (event.clientY - bounds.top) * canvas.height / bounds.height;
  setPosition(
    interpolate((px - plotLeft) / plotSize, preview.bounds[0]),
    interpolate(1 - (py - plotTop) / plotSize, preview.bounds[1]),
  );
}
canvas.addEventListener("pointerdown", event => {
  canvas.setPointerCapture(event.pointerId);
  pickPosition(event);
});
canvas.addEventListener("pointermove", event => {
  if (canvas.hasPointerCapture(event.pointerId)) pickPosition(event);
});
for (const command of [...buttons, "record_start", "record_stop"]) {
  $(command).addEventListener("click", () => control(command));
}
for (const button of modeButtons) button.addEventListener("click", () => control(button.dataset.mode));
$("height_source").addEventListener("change", async event => {
  const select = event.target;
  const source = select.value;
  select.disabled = true;
  heightRequest = "sending";
  feedback("height_feedback", "");
  try {
    const result = await get("/control", {command: "height_source", source});
    heightRequest = result.request_id;
  } catch (error) {
    heightRequest = null;
    select.value = state.height_source;
    feedback("height_feedback", error.message, true);
  }
});

function drawHeights(heights) {
  const plot = $("height_map"), brush = plot.getContext("2d");
  const values = heights.flat(), low = Math.min(...values), high = Math.max(...values);
  const rows = heights.length, cols = heights[0].length;
  if (plot.width !== cols * 32 || plot.height !== rows * 32) {
    plot.width = cols * 32;
    plot.height = rows * 32;
  }
  heights.forEach((row, y) => row.forEach((value, x) => {
    const t = (value - low) / Math.max(.02, high - low);
    brush.fillStyle = `rgb(${25 + 150*t}, ${80 + 125*t}, ${145 - 50*t})`;
    brush.fillRect(x * 32, (rows - 1 - y) * 32, 32, 32);
  }));
  $("range").textContent = `${cols} × ${rows} · 扫描高度 [${low.toFixed(3)}, ${high.toFixed(3)}] m · 高差 ${(high-low).toFixed(3)} m`;
}

async function refresh() {
  try {
    if (!catalog) {
      catalog = await get("/catalog");
      for (const [value, label] of Object.entries(catalog.terrains)) $("terrain_select").add(new Option(label, value));
      for (const [value, label] of Object.entries(catalog.height_sources)) $("height_source").add(new Option(label, value));
    }
    const next = await get("/state");
    if (!next.scene) return;
    const previous = state;
    state = next;
    const scene = state.scene;
    if (revision !== scene.revision) {
      revision = scene.revision;
      selectors(scene.terrain, scene.level);
      $("spawn_x").value = scene.x;
      $("spawn_y").value = scene.y;
      $("spawn_heading").value = scene.heading_deg;
      await updatePreview();
    }
    if (pendingScene && state.control_status?.request_id === pendingScene) {
      pendingScene = null;
      sceneBusy(false);
      feedback("scene_feedback", state.control_status.message, state.control_status.status === "error");
    }
    if (pendingTimer && state.timer_status?.request_id === pendingTimer) {
      pendingTimer = null;
      feedback("timer_feedback", state.timer_status.message);
    }
    if (previous?.reset_seconds !== state.reset_seconds) $("reset_seconds").value = state.reset_seconds;
    $("reset_seconds").disabled = !state.automatic_reset;
    $("apply_reset_time").disabled = !state.automatic_reset || Boolean(pendingTimer);
    $("reset_clock").textContent = !state.automatic_reset ? "文件地形仅手动复位" : state.reset_seconds
      ? `已运行 ${state.episode_time_s.toFixed(1)} / ${state.reset_seconds} s`
      : "定时重置已关闭";
    for (const id of buttons) $(id).disabled = false;
    $("pause").textContent = state.paused ? "继续" : "暂停";
    $("velocity_correction").setAttribute("aria-pressed", state.velocity_correction);
    $("ghost").setAttribute("aria-pressed", state.reference_visible);
    $("scan").setAttribute("aria-pressed", state.scan_visible);
    $("lidar_points").setAttribute("aria-pressed", state.lidar_points_visible);
    feedback("lidar_points_feedback", state.lidar_points_error ||
      (state.lidar_points_visible && !state.lidar_points_drawn ? "当前扫描没有有效回波" : ""), Boolean(state.lidar_points_error));
    for (const button of modeButtons) {
      button.disabled = false;
      button.setAttribute("aria-pressed", button.dataset.mode === state.scan_mode);
    }
    $("mode_help").textContent = modeHelp[state.scan_mode];
    let lidarMessage = "";
    if (state.height_source === "lidar" && ["real", "shuffled"].includes(state.scan_mode)) {
      if (state.lidar_frame_age_s === null) {
        lidarMessage = "雷达尚未生成有效高程图，策略暂用全零高程。";
      } else if (state.lidar_frame_age_s > 0) {
        lidarMessage = `本次雷达扫描缺测，沿用 ${state.lidar_frame_age_s.toFixed(1)} 秒前的高程图。`;
      }
    }
    $("lidar_status").textContent = lidarMessage;
    if (heightRequest !== "sending") {
      $("height_source").disabled = false;
      $("height_source").value = state.height_source;
      if (heightRequest && state.height_status?.request_id === heightRequest) {
        heightRequest = null;
        if (state.height_status.status === "error") feedback("height_feedback", state.height_status.message, true);
      }
    }
    const record = state.recording;
    $("record_start").disabled = record.active;
    $("record_stop").disabled = !record.active;
    const download = $("recording_download");
    download.hidden = !record.file;
    if (record.file) download.href = "/recordings/" + encodeURIComponent(record.file);
    feedback("recording_status", record.error || (record.active
      ? `正在录制 · ${record.seconds.toFixed(1)} s · 按 V 保存`
      : record.file ? "视频已保存" : "在 MuJoCo 窗口按 V 开始或停止录制。"), Boolean(record.error));
    feedback("status", `${state.paused ? "已暂停" : "实时连接"} · step ${state.step}`);
    const stops = spawnLabels(scene.terrain);
    const terrainLabel = catalog.terrains[scene.terrain] + (stops ? ` · 起点：${stops[scene.level]}` : state.automatic_reset ? ` L${scene.level}` : "");
    $("scene_current").textContent = `当前地形 ${terrainLabel} · 实际位置 (${state.root_pos[0].toFixed(2)}, ${state.root_pos[1].toFixed(2)}) m`;
    $("update").textContent = state.checkpoint;
    $("terrain").textContent = terrainLabel;
    $("joint").textContent = state.joint_rmse_rad.toFixed(3);
    $("episode").textContent = state.episode_time_s.toFixed(1);
    drawHeights(state.height);
    drawMap();
  } catch {
    feedback("status", "连接已断开", true);
  } finally {
    setTimeout(refresh, 200);
  }
}

refresh();
