# Webcam setup for the live timing test

`run_live.sh` measures the complete pipeline with two real webcams: capture,
stitching, detection and drawing the boxes. It measures speed, not accuracy, so
no cars or road trip are needed.

## What you need

- Jetson Nano, set up so that `run_timing.sh` works
- Two webcams of the same model (here: Microsoft LifeCam Studio)
- One stiff board, box or thick book, and strong tape
- Preferably a 5 V, 4 A barrel-plug adapter, with the cap on jumper J48.
  Micro-USB may not supply enough power for 10 W mode and two webcams.
  **Never use the Jetson Orin adapter: it is 19 V and the Nano needs 5 V.**

## Placing the cameras

Seen from above:

```
      street / detailed scene, several metres away
         \            overlap            /
          \              |              /
        [left cam]              [right cam]
      turned ~16° left        turned ~16° right
     ==============================================
           one stiff board, box or thick book
```

1. Put the cameras side by side, as close together as possible, at the same
   height.
2. Turn each one outward by about 16°, so that they are 30-35° apart in total.
   Two lines drawn with a protractor are a good guide. It need not be exact.
3. Tape them firmly. They must not move relative to each other afterwards.
4. Check the overlap: the right part of the left image and the left part of the
   right image should show the same objects.
5. Point the board at a scene with much detail, several metres away, such as a
   street or buildings through a window. Use daylight: webcams often slow down
   in the dark, which lowers the FPS.
6. Plug both webcams directly into the Nano, not into a hub.

## Running the test

Check that both cameras are found:

```bash
ls /dev/video*
```

Close other programs. Then measure in 10 W mode:

```bash
cd ~/dashcam
sudo nvpmodel -m 0
./experiments/run_live.sh 0 1
```

`0 1` are the numbers of `/dev/video0` and `/dev/video1`. Change them if the
list shows other numbers.

While it says `calibrating`, slowly turn the **whole board**, not the single
cameras. The left and right camera are recognised automatically. After that,
leave the board still until the script has finished.

Optionally repeat in 5 W mode, then switch back:

```bash
sudo nvpmodel -m 1
./experiments/run_live.sh 0 1
sudo nvpmodel -m 0
```

The results are saved in `~/dashcam_results.tar.gz`.

## If something goes wrong

| Message or problem | What to do |
|---|---|
| `A camera stopped sending images` | Use other USB ports and check the camera numbers |
| `No reliable alignment found` | Choose a scene with more detail, further away, or increase the overlap |
| The Nano switches off or restarts | Not enough power: use the 5 V, 4 A barrel plug |
