"""Auralis microphone panel."""

import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import omni.ext
import omni.timeline
import omni.usd
from omni import ui

from auralis_isaac import AcousticScene

from .monitor import Monitor


class Extension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self.scene = self.writer = self.monitor = None
        self.files = ExitStack()
        self.closing = (
            omni.usd.get_context()
            .get_stage_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.usd.StageEventType.CLOSING), lambda event: self.stop()
            )
        )
        self.window = ui.Window("Auralis", width=460, height=445)
        with self.window.frame, ui.VStack(spacing=5):
            self.scope = self.field("Geometry", "/", True)
            self.mic = self.field("Microphone", "", True)
            self.source = self.field("Source", "", True)
            self.door = self.field("Obstacle", "", True)
            self.drtf = self.field("Device IR", "")
            with ui.HStack():
                ui.Label("Show path")
                self.show = ui.CheckBox().model
                self.show.set_value(True)
                ui.Label("Box proxies")
                self.proxy = ui.CheckBox().model
            self.clip = self.field("Input WAV", "")
            self.output = self.field("Output WAV", str(Path.home() / "microphone.wav"))
            with ui.HStack():
                ui.Label("Source gain", width=100)
                self.gain = ui.FloatDrag(min=0, max=10, step=0.01).model
                self.gain.set_value(1.0)
            with ui.HStack():
                ui.Button("Record", clicked_fn=self.record)
                ui.Button("Stop", clicked_fn=self.stop)
                ui.Button("Listen", clicked_fn=self.listen)
            self.meter = ui.ProgressBar(height=10).model
            self.status = ui.Label("Select the source and microphone prims.")

    def field(self, title, initial, selection=False):
        with ui.HStack():
            ui.Label(title, width=100)
            model = ui.StringField().model
            model.set_value(initial)
            if selection:

                def use():
                    paths = omni.usd.get_context().get_selection().get_selected_prim_paths()
                    if paths:
                        model.set_value(paths[0])

                ui.Button("Selected", width=80, clicked_fn=use)
            return model

    def record(self):
        self.stop()
        try:
            self.scene = AcousticScene.from_stage(
                scope=self.scope.as_string, proxy=self.proxy.as_bool
            )
            if self.door.as_string:
                self.scene.add_obstacle(self.door.as_string)
            if self.drtf.as_string:
                self.scene.add_microphone_array(self.mic.as_string, device_ir=self.drtf.as_string)
            else:
                self.scene.add_microphone(self.mic.as_string)
            self.scene.add_source(
                self.source.as_string, audio=self.clip.as_string, gain=self.gain.as_float
            )
            self.scene.prepare()
            if self.show.as_bool:
                self.monitor = Monitor(self.scene.stage)
            path = Path(self.output.as_string).expanduser()
            stream = self.files.enter_context(path.open("xb"))
            self.writer = self.files.enter_context(wave.open(stream, "wb"))  # noqa: SIM115
            self.writer.setparams(
                (
                    self.scene.array.channels if self.scene.array else 1,
                    2,
                    self.scene.sample_rate,
                    0,
                    "NONE",
                    "",
                )
            )
            self.scene.start(self.write)
            omni.timeline.get_timeline_interface().play()
        except (ValueError, RuntimeError, OSError, ImportError, wave.Error) as error:
            self.stop()
            self.status.text = str(error)

    def write(self, block):
        self.writer.writeframes((np.clip(block.T, -1, 1) * 32767).astype("<i2").tobytes())
        level = 10 * np.log10(max(1.0e-12, float(np.mean(block**2))))
        self.meter.set_value(float(np.clip((level + 80) / 80, 0, 1)))
        if self.monitor:
            self.monitor.update(self.scene)
        self.status.text = f"{self.scene.cursor / self.scene.sample_rate:.2f} s    {level:.1f} dBFS"

    def stop(self):
        if self.scene:
            self.scene.stop()
            self.scene = None
        if self.monitor:
            self.monitor.close()
            self.monitor = None
        self.meter.set_value(0.0)
        self.files.close()
        self.writer = None
        self.status.text = "Stopped"

    def listen(self):
        self.stop()
        try:
            import sounddevice as sd
            from scipy.io.wavfile import read

            fs, data = read(Path(self.output.as_string).expanduser())
            sd.play(data, fs)
        except (ImportError, ValueError, OSError, RuntimeError) as error:
            self.status.text = str(error)

    def on_shutdown(self):
        self.closing = None
        self.stop()
        self.window.destroy()
        self.window = None
