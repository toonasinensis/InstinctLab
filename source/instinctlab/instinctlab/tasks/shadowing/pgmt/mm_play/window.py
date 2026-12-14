import numpy as np
from contextlib import contextmanager

import glfw
import mujoco

from .motion import NEUTRAL

PAD_BUTTONS = (
    glfw.GAMEPAD_BUTTON_A,
    glfw.GAMEPAD_BUTTON_B,
    glfw.GAMEPAD_BUTTON_X,
    glfw.GAMEPAD_BUTTON_Y,
    glfw.GAMEPAD_BUTTON_LEFT_BUMPER,
    glfw.GAMEPAD_BUTTON_RIGHT_BUMPER,
    glfw.GAMEPAD_BUTTON_BACK,
    glfw.GAMEPAD_BUTTON_START,
    glfw.GAMEPAD_BUTTON_GUIDE,
    glfw.GAMEPAD_BUTTON_LEFT_THUMB,
    glfw.GAMEPAD_BUTTON_RIGHT_THUMB,
    glfw.GAMEPAD_BUTTON_DPAD_UP,
    glfw.GAMEPAD_BUTTON_DPAD_DOWN,
    glfw.GAMEPAD_BUTTON_DPAD_LEFT,
    glfw.GAMEPAD_BUTTON_DPAD_RIGHT,
)


class Window:
    def __init__(self, model):
        self.model = model
        self.scene = None
        self.context = None
        self.paused = self.reset = False
        self.record_toggle = False
        self.ghost = self.scan = True
        self.lidar_points = False
        self.lidar_error = ""
        self.drawn_returns = 0
        self.gamepad = None
        self.cursor = (0.0, 0.0)

    @contextmanager
    def open(self):
        if not glfw.init():
            raise RuntimeError("GLFW could not open a display. Use --headless for a CLI check.")
        try:
            self.window = glfw.create_window(1150, 800, "PGMT mm_play", None, None)
            if not self.window:
                raise RuntimeError("GLFW could not create the MuJoCo window")
            glfw.make_context_current(self.window)
            self.cursor = glfw.get_cursor_pos(self.window)
            glfw.set_key_callback(self.window, self.key)
            glfw.set_cursor_pos_callback(self.window, self.mouse)
            glfw.set_scroll_callback(self.window, self.zoom)
            self.camera = mujoco.MjvCamera()
            self.camera.azimuth, self.camera.elevation, self.camera.distance = 135, -25, 4.3
            self.options = mujoco.MjvOption()
            self.options.geomgroup[3] = 0
            self.perturbation = mujoco.MjvPerturb()
            self.set_model(self.model)
            try:
                yield self
            finally:
                if self.context is not None:
                    self.context.free()
        finally:
            glfw.terminate()

    def set_model(self, model):
        scene = mujoco.MjvScene(model, maxgeom=max(2000, model.ngeom + 1400))
        font_scale = mujoco.mjtFontScale.mjFONTSCALE_100
        if self.context is not None:
            self.context.free()
            self.context = None
        try:
            context = mujoco.MjrContext(model, font_scale)
        except RuntimeError:
            if self.scene is not None:
                self.context = mujoco.MjrContext(self.model, font_scale)
            raise
        self.model, self.scene, self.context = model, scene, context

    def aim_from_spawn(self, sim):
        self.options.geomgroup[4:6] = sim.escalators is not None
        if sim.terrain["kind"] in ("escalator", "spiral_staircase"):
            self.camera.azimuth = np.degrees(sim.heading)
            self.camera.elevation = -12
            self.camera.distance = 3.5

    def key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_R:
            self.reset = True
        elif key == glfw.KEY_G:
            self.ghost = not self.ghost
        elif key == glfw.KEY_H:
            self.scan = not self.scan
        elif key == glfw.KEY_V:
            self.record_toggle = not self.record_toggle
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    def mouse(self, window, x, y):
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= 0.3 * (x - self.cursor[0])
            self.camera.elevation = float(np.clip(self.camera.elevation + 0.3 * (y - self.cursor[1]), -89, 89))
        self.cursor = (x, y)

    def zoom(self, window, x, y):
        self.camera.distance = float(np.clip(self.camera.distance * np.exp(-0.1 * y), 0.8, 30.0))

    def sample(self):
        previous = self.gamepad
        axes, buttons = NEUTRAL, 0
        self.gamepad = None
        for index in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
            state = glfw.get_gamepad_state(index)
            if state is not None:
                self.gamepad = index
                lx, ly, rx, ry, lt, rt = state.axes
                axes = (lx, -ly, rx, -ry, (lt + 1) / 2, (rt + 1) / 2)
                buttons = sum(int(state.buttons[button]) << bit for bit, button in enumerate(PAD_BUTTONS))
                break
        if previous != self.gamepad:
            name = glfw.get_gamepad_name(self.gamepad) if self.gamepad is not None else "disconnected"
            print(f"[GAMEPAD] {name}", flush=True)
        if not glfw.get_window_attrib(self.window, glfw.FOCUSED):
            return axes, buttons

        def held(key):
            return int(glfw.get_key(self.window, key) == glfw.PRESS)

        dx = held(glfw.KEY_D) - held(glfw.KEY_A)
        dy = held(glfw.KEY_W) - held(glfw.KEY_S)
        yaw = held(glfw.KEY_E) - held(glfw.KEY_Q)
        if dx or dy:
            scale = (0.5 if held(glfw.KEY_Z) else 1.0) / np.hypot(dx, dy)
            axes = (dx * scale, dy * scale, *axes[2:])
        if yaw:
            axes = (*axes[:2], yaw * (0.5 if held(glfw.KEY_Z) else 1.0), 0.0, *axes[4:])
        return axes, buttons

    def draw(self, sim, recording_label=""):
        self.camera.lookat[:] = sim.root_pos + [0, 0, -0.15]
        mujoco.mjv_updateScene(
            self.model, sim.data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene
        )
        if self.ghost:
            start = self.scene.ngeom
            groups = self.options.geomgroup[4:6].copy()
            if sim.escalators is not None:
                self.options.geomgroup[4:6] = 0
            mujoco.mjv_addGeoms(
                self.model, sim.reference, self.options, self.perturbation, mujoco.mjtCatBit.mjCAT_DYNAMIC, self.scene
            )
            self.options.geomgroup[4:6] = groups
            for index in range(start, self.scene.ngeom):
                self.scene.geoms[index].rgba[:] = (0.25, 0.95, 0.85, 0.28)
        if self.scan:
            points = sim.scan_points
            points = points[np.isfinite(points).all(axis=1)]
            heights = points[:, 2]
            relative_heights = (heights - heights.min()) / max(0.02, np.ptp(heights)) if heights.size else heights
            for point, height in zip(points, relative_heights):
                color = np.array(
                    [0.18 + 0.30 * height, 0.52 + 0.30 * height, 0.85 - 0.25 * height, 0.85], dtype=np.float32
                )
                mujoco.mjv_initGeom(
                    self.scene.geoms[self.scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.012),
                    point + [0, 0, 0.014],
                    np.eye(3).ravel(),
                    color,
                )
                self.scene.ngeom += 1
        self.drawn_returns = 0
        if self.lidar_points:
            try:
                returns = sim.lidar_returns()
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self.lidar_points = False
                self.lidar_error = str(error)
            else:
                self.lidar_error = ""
                capacity = min(1024, self.scene.maxgeom - self.scene.ngeom)
                if capacity > 0 and len(returns):
                    count = min(capacity, len(returns))
                    indices = np.linspace(0, len(returns) - 1, count, dtype=np.intp)
                    size, rotation = np.full(3, 0.012), np.eye(3).ravel()
                    color = np.array([1.0, 0.42, 0.05, 1.0], dtype=np.float32)
                    for point in returns[indices]:
                        mujoco.mjv_initGeom(
                            self.scene.geoms[self.scene.ngeom],
                            mujoco.mjtGeom.mjGEOM_SPHERE,
                            size,
                            point,
                            rotation,
                            color,
                        )
                        self.scene.ngeom += 1
                    self.drawn_returns = count
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
        mujoco.mjr_render(viewport, self.scene, self.context)
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            viewport,
            "WASD move   Q/E turn   Z slow   Space pause   R reset   G ref   H scan   V record",
            "Paused" if self.paused else "",
            self.context,
        )
        if recording_label:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                recording_label,
                "",
                self.context,
            )
        glfw.swap_buffers(self.window)

    def capture_rgb(self, width, height):
        if self.context.offWidth < width or self.context.offHeight < height:
            mujoco.mjr_resizeOffscreen(width, height, self.context)
        viewport = mujoco.MjrRect(0, 0, width, height)
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        try:
            mujoco.mjr_render(viewport, self.scene, self.context)
            mujoco.mjr_readPixels(pixels, None, viewport, self.context)
        finally:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        return pixels[::-1].tobytes()
