# drone-gps-free

Indoor position hold for a cheap Wi-Fi toy drone, with no GPS. A Mac reads the drone's video,
estimates motion from the cameras and sends stick commands back over Wi-Fi.

This is a personal project and it is work in progress. The last test hit an obstacle. Treat the code
as experimental.

## Hardware

- A foldable E88-class Wi-Fi toy drone with a front and a belly camera (640x480, one streams at a
  time). No GPS and no telemetry. It uses its own Wi-Fi: UDP 8090 for control, 8080 for video.
- A Mac. Depth inference was run on Apple's GPU (MPS).
- Optional: an Android phone over USB (adb) as a relay, so the Mac can stay online.

## Status

- Belly-camera position hold has worked in free flight (optical flow on the floor, no map). In the
  best early runs it stayed within about 13 cm of the spot for up to 46 s. The centimetre figures
  assume a height of 0.5 m that was not measured.
- Take-off drift is still large.
- Front-camera hold, height control and landing changes are less tested.
- Autonomous missions are locked off (`axes_checked` is false in `hold_config.json`). They have only
  run in the simulator.

## Setup

Python 3 with `numpy`, `opencv-contrib-python`, `scipy`, `Pillow` and `torch`.

Model weights are not included. Put them here if you need them:

- Depth map (and features that use it): Depth Anything V2 Metric-Hypersim-Small, from
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small
  as `models/depth_anything_v2_metric_small/depth_anything_v2_metric_hypersim_vits.pth`
  (the hash is checked in `depth_model.py`).
- Object detection: NanoDet-Plus-m from the OpenCV model zoo, as
  `models/nanodet/object_detection_nanodet_2022nov.onnx`.

## Running it

Without a drone:

    python3 sim_drone.py --selftest
    python3 drone_video.py --sim        # panel with a simulated drone
    python3 drone_keys.py --sim         # in a second terminal

With the drone (read the safety notes first):

    python3 fly.py --check              # checks Wi-Fi, drone, video and disk, no flight
    python3 drone_video.py --record     # video panel at http://127.0.0.1:8770/
    python3 drone_keys.py --record      # keyboard: T take off, L land, B hold, ESC emergency stop

Add `--direct` to `drone_video.py` when the Mac is joined to the drone's Wi-Fi without the phone.
`fly.py` without `--check` starts a real flight. Set `DRONE_SSID` to your drone's Wi-Fi name (the
default `WIFI_4K__XXXXXX` is a placeholder) and check the drone address at the top of `fly.py`.

## Layout

- `drone_video.py`, `drone_keys.py`, `fly.py`: the live programs.
- `floor_flow.py`, `autotrim.py`, `front_*.py`, `height_hold.py`: estimation and control.
- `sim_drone.py`: a light simulator. Its parameters are partly guesses.
- `depth_*.py`, `floor_map.py`, `front_map.py`, `room_map.py`: mapping.

Every script has a header saying what it reads, writes and how to run it.

## Safety

Toy drones drift. Keep people away, clear the room of things it can hit, keep ESC within reach, and
do bench tests with the propellers off.

## Licence

MIT, see `LICENSE`. Third-party notices are in `NOTICE`.
