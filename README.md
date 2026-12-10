# Camera-Based Line Following and Pillar Avoidance

Final Project, Robotics Class

An autonomous robot that follows a black line using a camera, detects red and green pillars
with a YOLOv8 model, passes **red pillars on the right** and **green pillars on the left**,
and returns to the line after each pillar.

## Group members

| Name |
|---|
| [LY Sokpisey] |
| [LINH Kimsourmana] |

## Hardware

- Raspberry Pi [model, e.g. Pi 4 4GB], 64-bit OS
- USB camera, 640x480, mounted at the front and tilted toward the floor
- Motor controller [Arduino / ESP32 model] connected to the Pi by USB serial (`/dev/ttyUSB0`, 115200 baud)
- Motor driver [model], [number] DC motors, chassis, [wheel type]
- Battery [type and voltage]
- Track: black tape line on a light floor, with red and green pillars

Serial commands sent by the Pi (one per line): `FORWARD,<speed>`, `LEFT,<speed>`,
`RIGHT,<speed>`, `STOP,0`. A command is sent only when the decision changes.

## Files

| File | Purpose |
|---|---|
| `robot.py` | Main program (rename to match your final file name) |
| `best.onnx` | Trained YOLOv8n model for red and green pillars |
| `README.md` | This file |

## Setup

```bash
python3 -m venv ~/yolo && source ~/yolo/bin/activate
pip install --upgrade pip
pip install "numpy==1.23.5" onnxruntime==1.16.3 flask==3.0.0 opencv-python-headless==4.9.0.80 pyserial
pip install ultralytics
```

Put `best.onnx` in the same folder as the program. Plug in the motor controller (it must
appear as `/dev/ttyUSB0`, otherwise change `PORT` at the top of the file) and the camera.

### How the model was made

YOLOv8n trained on the Roboflow red/green dataset from the course reference page, image size
320, then exported:

```bash
yolo detect train model=yolov8n.pt data=data.yaml imgsz=320 epochs=200 batch=16
yolo export model=best.pt format=onnx imgsz=320 opset=12 dynamic=False simplify=False nms=True
```

The class names contain "red" and "green" (`redbox`, `greenbox`), and the program maps
them to RED and GREEN by name.

## How to run

1. Start the program:
   ```bash
   source ~/yolo/bin/activate
   python3 obstacle.py
   ```
2. On a laptop or phone on the same network, open `http://<PI_IP>:5000`.
3. Check the video: the line should have a red dot on it, and pillars should have colored boxes.
4. Place the robot on the line and press **START**. Press **STOP** to halt it.

The robot does not move until START is pressed. It drives without needing the browser open
once started. If the camera freezes for more than 0.5 s, or the control code raises an error,
the robot stops.

## Method

### Line following

1. Only the **bottom 40%** of the image is used.
2. Pixels that are dark (HSV value <= 80) and not colorful (saturation <= 90) are marked as line.
3. The **largest dark area** with more than 300 pixels is taken as the line, and its center
   `cx` is found. Detected pillar boxes are blanked out first, so a dark pillar is not
   mistaken for the line.
4. `cx` is smoothed over frames, and the error from the image center is computed
   (-1 far left to +1 far right).
5. Because the robot only has `FORWARD`, `LEFT` and `RIGHT` commands, steering is **pulsed
   proportional control**:
   - small error (inside a 12% dead band): drive forward
   - medium error: alternate `LEFT`/`RIGHT` and `FORWARD` in a 0.3 s cycle, with the share of
     turning growing with the error
   - large error: turn continuously
6. **Lost line:** after 0.3 s without a line, the robot searches. It turns toward the side
   where the line was last seen, then the other side, then back to center, then creeps
   forward, and repeats with wider sweeps (up to 1.0 s per sweep) until the line is found.
   If a pillar is directly ahead and hiding the line, it keeps driving forward instead.

### Pillar detection

A YOLOv8n ONNX model (image size 320, confidence 0.5) runs in its own thread, so line
following is not slowed down. Each detection gives a color (RED or GREEN), a box and the box
area. Results older than 0.6 s are ignored.

A pillar triggers avoidance when all of these are true:
- its box area is at least `PILLAR_TRIGGER_AREA` (25000 px, which means it is close)
- its center is between 10% and 90% of the image width (it is in the robot's path)
- the same color is seen in 2 consecutive detection results (this filters false detections)
- at least 0.5 s has passed since the last avoidance

If several pillars qualify, the biggest (closest) one is used.

### Pillar avoidance

RED means pass on the **right**, so the robot turns right. GREEN means pass on the **left**,
so the robot turns left. The sequence is:

| Step | What the robot does |
|---|---|
| **TURN** | Turns away from the pillar until the pillar's inner edge reaches the side of the image (or the pillar leaves the view for 0.3 s). Minimum 0.5 s, maximum 1.5 s. |
| **SIDE** | Drives forward for 1.0 s to gain sideways distance. |
| **UNTURN** | Turns back for the same time it turned away, so it faces the track direction again. |
| **PASS** | Drives straight for 1.5 s to go past the pillar. |
| **RETURN** | Turns back toward the line in short pulses and drives forward until the line appears in the lower part of the image (up to 6 s). |
| **ALIGN** | Turns until the line is in the middle third of the image, then hands control back to line following. |

While in RETURN or ALIGN, a new pillar can start another avoidance. This lets the robot handle
**several pillars in one continuous run**.

### Optional finish detection

If `FINISH_ENABLED = True`, the robot stops when a wide black bar covers most of the bottom of
the image for 8 frames in a row. It is off by default.

## Settings

All settings are constants at the top of the program.

| Setting | Meaning |
|---|---|
| `FORWARD_SPEED`, `TURN_SPEED`, `AVOID_*_SPEED` | Motor speed sent to the controller (50) |
| `LINE_MAX_VAL`, `LINE_MAX_SAT` | How dark and how colorless a pixel must be to count as line |
| `STEER_DEADBAND`, `STEER_GAIN`, `STEER_PERIOD` | Line-following smoothness |
| `PILLAR_TRIGGER_AREA` | Box area at which avoidance starts. Lower it to react earlier. |
| `AVOID_TURN_MIN/MAX`, `AVOID_SIDE_TIME`, `AVOID_PASS_TIME` | Avoidance shape and clearance |
| `CONF` | YOLO confidence threshold |

## Limitations

- Avoidance steps are timed, so they depend on battery charge and floor grip. Re-tune the
  times if the battery or floor changes.
- Line detection depends on lighting. Strong or wide shadows can be mistaken for the line.
- Pillars need enough space between them for the robot to find the line again.

## Demo video
**Demonstration video:** [https://drive.google.com/drive/folders/1GV2cZ0SLrxskIIynyPyrS9Y-u8HgVTnA?usp=sharing]
