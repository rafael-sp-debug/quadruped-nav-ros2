"""Shared helpers for the media recorders: extra filming cameras spawned into the running Gazebo world, and the bridge for them."""
from __future__ import annotations

import os
import subprocess
import time


def camera_sdf(name: str, pose, width: int, height: int, hfov: float, rate: float, movable: bool = False) -> str:
    """SDF of a model carrying one camera sensor that publishes the Gazebo topic /doc/<name>.

    A fixed camera is a static model. A camera that is teleported every frame (movable=True) must not be static:
    in this Gazebo release set_pose answers true for a static model but does not move it. It is a weightless-in-
    effect dynamic body instead: gravity off, no collisions, so it stays wherever it is put.
    """
    x, y, z, roll, pitch, yaw = pose
    static = "false" if movable else "true"
    body = "<gravity>false</gravity><inertial><mass>0.1</mass></inertial>" if movable else ""
    return f"""<?xml version="1.0"?><sdf version="1.8">
    <model name="cam_{name}"><static>{static}</static><pose>{x} {y} {z} {roll} {pitch} {yaw}</pose>
      <link name="l">{body}<sensor name="c" type="camera"><topic>/doc/{name}</topic><update_rate>{rate}</update_rate>
        <always_on>1</always_on><camera><horizontal_fov>{hfov}</horizontal_fov>
        <image><width>{width}</width><height>{height}</height></image><clip><near>0.05</near><far>60</far></clip>
        </camera></sensor></link></model></sdf>"""


def spawn_camera(world: str, sdf: str, path: str, timeout: float = 90.0) -> None:
    """Insert a camera model into the RUNNING Gazebo world through its create service.

    Launch files derive map / route file names from the world name, so loading a modified copy of the world
    from another path would break them; adding the entity to the live world leaves the stack untouched.
    Retries until the world is up (the call fails while Gazebo is still starting).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(sdf)
    deadline = time.time() + timeout
    while True:
        done = subprocess.run(
            ["ign", "service", "-s", f"/world/{world}/create", "--reqtype", "ignition.msgs.EntityFactory",
             "--reptype", "ignition.msgs.Boolean", "--timeout", "3000", "--req", f'sdf_filename: "{path}"'],
            capture_output=True, text=True)
        if done.returncode == 0 and "true" in done.stdout:
            return
        if time.time() > deadline:
            raise RuntimeError(f"could not create the camera in world {world}: {done.stdout} {done.stderr}")
        time.sleep(2)


def start_image_bridge(names) -> subprocess.Popen:
    """ros_gz_bridge for the filming cameras: Gazebo /doc/<name> -> ROS /doc/<name> (sensor_msgs/Image)."""
    return subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge"]
                            + [f"/doc/{n}@sensor_msgs/msg/Image[ignition.msgs.Image" for n in names],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
