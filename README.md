# Speed Limit Sign Recognition on Jetson Nano (CUDA)

Real-time recognition of speed limit signs (30, 50, 70, 80, 90, 110, 130 km/h) on an NVIDIA Jetson Nano, using our own CUDA kernels and classical image processing. **No neural network, no OCR library.**

The program reads the Jetson camera or a video file and shows the last confirmed limit in the top-left corner: `Speed limit: 50 km/h`.

Master IoT project (GPU/CUDA course) by **Bezawit Asrat Ayalew** and **Chaïna Abdallah**.

## How it works

Each frame (1280×720) is resized to 640×360, then:

| Step            | Where             | Method                                                                                       |
| --------------- | ----------------- | -------------------------------------------------------------------------------------------- |
| 1. Red mask     | GPU (own kernel)  | red if `R > 80`, red > 50 % of `R+G+B`, `R > G + 40`                                         |
| 2. Clean mask   | GPU (own kernels) | 3×3 erosion then dilation (opening)                                                          |
| 3. Find circles | CPU               | flood fill, box filters, circularity `C = 4πA/P² > 0.85`                                     |
| 4. Read number  | CPU               | 32×32 patch compared with templates; score ≥ 0.50 and margin ≥ 0.15, otherwise unknown (`?`) |
| 5. Confirm      | CPU               | 5 identical readings before the display changes                                              |
| 6. Display      | GPU (cudaFont)    | white text on black, top-left                                                                |

## Hardware setup

Jetson Nano with an Arducam IMX519 CSI camera on a 3D-printed stand.

<img src="screenshots/setup.jpg" width="400" alt="Jetson Nano and camera setup">

## Screenshots

Debug output while testing: for each candidate, its size and circularity `C` (`CIRCLE` or `rejected`), then the reading with the best and second-best template scores (`-1` = unknown).

| Debug output                                      |
| ------------------------------------------------- | --------------------------------------- |
| ![debug output 1](screenshots/debug-output-1.jpg) |
| Reading the number                                | Empty circle                            |
| ---                                               |
| ![readings](screenshots/readings.png)             | ![detection](screenshots/detection.png) |

Red mask in green, detected circles in yellow, reading above each box. Left: `110` is read correctly, while the `90` sign is not clear enough and gives `?`; with two signs in view the display is not updated. Right: an empty circle is detected but read as `?`.

Templates used (32×32):

![templates](screenshots/templates.png)

Confirmations and timing in the terminal (50 → 30 → 80):

![terminal](screenshots/terminal.png)

Evaluation on the test sequence:

![evaluation](screenshots/evaluation.png)

## Results (test sequence, 453 processed frames)

- Detection recall: **0.89** (IoU ≥ 0.5), 0.11 false candidates per image
- Wrong speed values: **0**, incorrect display updates: **0**
- Processing: **28 ms per frame** (GPU 13 ms + CPU 14 ms)

## Repository

```
video_viewer.cu    source code (C++/CUDA)
CMakeLists.txt     build configuration
templates/         templates used (32×32 PGM)
setfocus.py        camera focus script
evaluation/        evaluate.py, logs and ground truth of the test sequence
screenshots/       images used in this README
```

## Build and run (on the Jetson Nano)

Requires JetPack with CUDA and [jetson-utils](https://github.com/dusty-nv/jetson-utils).

```bash
cmake .
make

# live camera (then set the focus in a second terminal)
./video_viewer csi://0 display://0 --input-flip=rotate-180
python3 setfocus.py 270

# or a recorded video
./video_viewer my_video.mkv display://0
```

Run it from this folder: the program loads `templates/` from the current directory.

## Evaluate

```bash
cd evaluation
python3 evaluate.py H
```

## Limitations

- Fails in dim light and at side angles around 45°
- The recorded video and the live camera need their own templates
- One sign at a time; red-ringed signs only

## Acknowledgements

Based on the starting code (`video_viewer.cu`) and focus script (`setfocus.py`) provided in the Master IoT GPU/CUDA course. Uses NVIDIA jetson-utils.
