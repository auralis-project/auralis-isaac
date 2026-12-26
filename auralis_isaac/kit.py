"""Synchronize audio with PhysX in Kit."""

import omni.physx
import omni.timeline
import omni.usd


class Session:
    def __init__(self, scene, callback):
        self.scene, self.callback = scene, callback
        self.timeline = omni.timeline.get_timeline_interface()
        self.physics = omni.physx.get_physx_interface()
        self.handles = [
            self.physics.subscribe_physics_on_step_events(self._tick, False, 0),
            self.timeline.get_timeline_event_stream().create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.STOP), self._reset
            ),
            omni.usd.get_context()
            .get_stage_event_stream()
            .create_subscription_to_pop_by_type(int(omni.usd.StageEventType.CLOSING), self._close),
        ]

    def _tick(self, dt):
        time = self.timeline.get_current_time() * self.scene.stage.GetTimeCodesPerSecond()
        block = self.scene.step(dt, time=time, physics=self.physics)
        if self.callback and block.size:
            self.callback(block)

    def _reset(self, event):
        self.scene.reset()

    def _close(self, event):
        self.scene.stop()

    def close(self):
        self.handles.clear()
        self.callback = None
