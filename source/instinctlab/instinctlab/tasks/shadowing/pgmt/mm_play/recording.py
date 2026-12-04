from ..msic.pgmt_recording import VideoRecorder


class WindowRecorder(VideoRecorder):
    @property
    def label(self):
        if self.active:
            return f"REC  {self.frames / self.fps:.1f} s"
        if self.error:
            return "Recording failed. See playback log."
        if self.file:
            return f"Saved {self.file}"
        return ""

    def toggle(self, checkpoint, terrain):
        if self.active:
            self.finish()
            return
        self.error = None
        try:
            self.start(checkpoint, terrain["kind"], terrain["level"])
        except (OSError, RuntimeError) as error:
            self.report_error(error)
        else:
            print(f"[RECORDING] Started {self.path}", flush=True)

    def capture_window(self, clock, window):
        try:
            self.capture_frame(clock, lambda: window.capture_rgb(self.width, self.height))
        except (OSError, RuntimeError, ValueError) as error:
            self.report_error(error)
            self.finish()

    def finish(self):
        if not self.active:
            return
        try:
            self.stop()
        except (OSError, RuntimeError) as error:
            self.report_error(error)
        else:
            if self.frames:
                print(f"[RECORDING] Saved {self.path}", flush=True)

    def report_error(self, error):
        self.error = str(error)
        print(f"[RECORDING] {self.error}", flush=True)
