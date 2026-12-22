# Controlling a kickflip: a ROS 2 simulation of a smart robotic skateboard

**A skateboard that feels like any other board, but measures every trick and quietly steers the flip in mid-air.**
Four tungsten weights slide inside an ordinary-looking deck. An IMU tells the board which trick you are doing, and
in the quarter of a second the board spends in the air, the weights move to land it flat. After the session, the
same data becomes coaching you can act on.

<p align="center">
  <a href="doc/kickflip_demo1_big_correction.mp4"><img src="doc/gifs/kickflip_demo1_big_correction.gif" width="100%" alt="Kickflip without and with weight correction"></a>
  <br><em>The same kickflip twice in Gazebo (10× slow motion). Left: weights parked, the board over-rotates and is
  not caught (60° off). Right: the weights slow the flip and it lands 8° from flat.</em>
</p>

ROS 2 Jazzy · Gazebo Harmonic · ros2_control · MuJoCo · Python + C++ · everything here is simulation; the board
has not been built yet.

---

## Contents
1. [The idea](#1-the-idea)
2. [Demos: identify, control, coach](#2-demos-identify-control-coach)
3. [Hardware](#3-hardware)
4. [Software](#4-software)
5. [Simulation: how it was built](#5-simulation-how-it-was-built)
6. [Results](#6-results)
7. [Run it](#7-run-it)
8. [Limits and next steps](#8-limits-and-next-steps)

---

## 1. The idea

Learning a kickflip takes hundreds of attempts, and most of them fail by a few degrees. You flicked a little too
hard or too soft, and the board turned 20° too far or too short by the time your feet came down. Two things would
help: knowing *what* went wrong on each attempt, and a board that can rescue the near misses while you learn.

**Goals**
* **Help the skater get better with real data.** An IMU in the deck records every attempt. The board finds the
  pop, the flick, the free rotation, the catch and the landing. It works out how far from flat the board was at the
  catch and why, and gives feedback the skater can actually act on.
* **Make tricks more stable with robotics.** In the air nothing can push on the board, so its angular momentum is
  fixed. What the board *can* change is its own inertia. Moving mass outward slows a rotation and moving it inward
  speeds it up, the way a figure skater pulls in her arms. Two pairs of weights do this for the flip and for the
  nose / shove-it axis. Over the ~0.25 s of free rotation that is enough to turn a 15–60° miss into a landing.
* **Feel exactly like a normal skateboard.** This is not an electric skateboard. Shape, size, deck thickness,
  trucks, wheels, bolt pattern and weight all stay within the range of a normal complete. Nothing sits on the grip
  side and nothing drives the wheels. With the battery flat, it is just a skateboard.
* **Simulate with the real board in mind.** Real deck geometry (measured from an open-source deck outline and
  mold), real part sizes and masses, motor force and speed limits, an IMU with noise, and control from the IMU alone.
  Each modelling choice is documented, with what it leaves out.

## 2. Demos: identify, control, coach

### Identify and control

Every attempt is run twice from the same inputs: once with the weights parked, once with the controller on. The
renders, the IMU, the weights seen from above and their target vs actual positions all play in sync. Click a GIF for
the full-resolution video.

| | Big correction | Fine correction |
|---|---|---|
| **Kickflip**<br>pop + front-foot flick | [<img src="doc/gifs/kickflip_demo1_big_correction.gif" width="420">](doc/kickflip_demo1_big_correction.mp4)<br>60° off, not caught → **8°** | [<img src="doc/gifs/kickflip_demo2_fine_correction.gif" width="420">](doc/kickflip_demo2_fine_correction.mp4)<br>15° → **1°**; the weight plot is zoomed to show the PID's small adjustments |
| **Tre flip**<br>flip + 360 shove-it | [<img src="doc/gifs/treflip_demo1_big_correction.gif" width="420">](doc/treflip_demo1_big_correction.mp4)<br>71° off, not caught → **10°** | [<img src="doc/gifs/treflip_demo2_fine_correction.gif" width="420">](doc/treflip_demo2_fine_correction.mp4)<br>18° → **3°** |

How to read them:
* **"Identified: Kickflip / Tre flip"** appears 8 ms into the free rotation. The board recognises the trick from the
  gyro's yaw rate: about 3 rad/s for a kickflip, about 15 rad/s for a tre flip. The trick sets the control goal.
* In the kickflip videos the **front foot is ringed and its push drawn as an arrow**, and the flick plays at 30× slow
  motion.
* **"predicted error at the catch"** is what the controller expects the landing to be, re-planned every 10 ms. Watch
  it fall as the weights move.
* Each video runs **until the board hits the ground**.

### Coach: the attempt report

After every attempt, a separate process that only listens to the IMU writes a one-slide report. It gives the
verdict, the trick it identified, the phases, the key numbers and room for improvement. When the correction was on,
the report also shows what the weights did and how the attempt would have landed without them.

| Kickflip | Tre flip |
|---|---|
| [<img src="doc/reports/kickflip_trial_1_report.png" width="420">](doc/reports/kickflip_trial_1_report.png)<br>trial 1: big miss, correction off | [<img src="doc/reports/treflip_trial_1_report.png" width="420">](doc/reports/treflip_trial_1_report.png)<br>trial 1: big miss, correction off |
| [<img src="doc/reports/kickflip_trial_2_report.png" width="420">](doc/reports/kickflip_trial_2_report.png)<br>trial 2: the same attempt, correction on | [<img src="doc/reports/treflip_trial_2_report.png" width="420">](doc/reports/treflip_trial_2_report.png)<br>trial 2: the same attempt, correction on |
| [<img src="doc/reports/kickflip_trial_3_report.png" width="420">](doc/reports/kickflip_trial_3_report.png)<br>trial 3: near miss, correction off | [<img src="doc/reports/treflip_trial_3_report.png" width="420">](doc/reports/treflip_trial_3_report.png)<br>trial 3: near miss, correction off |
| [<img src="doc/reports/kickflip_trial_4_report.png" width="420">](doc/reports/kickflip_trial_4_report.png)<br>trial 4: the same attempt, correction on | [<img src="doc/reports/treflip_trial_4_report.png" width="420">](doc/reports/treflip_trial_4_report.png)<br>trial 4: the same attempt, correction on |

The advice only covers things a skater can change on purpose: flick harder or softer (and roughly by how much),
pop further back on the tail, foot placement, and for tre flips the back-foot scoop. It never says "catch 10 ms
later", because nobody can do that on purpose.

### Coach: the session summary (future feature)

<p align="center"><img src="doc/reports/performance_summary_sample.png" width="100%" alt="Performance summary"></p>

Over many sessions, the app would sum up one trick: success rate with and without the weights, average pop height
and catch time, why attempts missed, how far the flip usually gets, and coach's notes drawn from those numbers. For
example, *"72 % of your misses are under-rotated flips: pop a little further back on the tail so your front foot
drags off the heel edge with more force"*. **There is no real riding data yet**, so this slide is drawn from a
clearly labelled made-up sample (`tools/performance_summary.py`). It shows the format, not a result.

## 3. Hardware

<p align="center"><img src="doc/hardware_overview.png" width="100%" alt="Hardware overview"></p>

### It still feels like a skateboard

| | Normal popsicle board | This board |
|---|---|---|
| Shape | 8.0" × 31.5", 14" wheelbase | same; outline from an open-source deck file, 20° kicks and concave (R 476 mm) measured from an open-source mold |
| Deck thickness | 7-ply maple, 10–13 mm | 11 mm hollow composite: 1.5 mm top skin, 1.0 mm bottom skin, channels inside |
| Grip side | grip tape | grip tape: no buttons, lights or bumps |
| Trucks, wheels | 139 mm trucks, 52 mm wheels | the same sizes; ride height and turning unchanged (the pods sit inside the truck's footprint) |
| Bolt pattern | 54 × 41.3 mm "new school" | the same, with brass inserts in the composite |
| Weight | complete 2.0–2.9 kg | 2.75 kg |
| Balance | centred | centred: each pair moves in mirror, so the centre of mass never shifts |
| Without power | — | the gearmotors can't be back-driven, so the weights stay parked: a normal board |

The design rule: **anything a skater touches, sees or feels while riding stays standard.** The robotics live where a
normal board already has mass and space: inside the deck's thickness and next to the truck baseplates.

### The moveable weights
* **Two mirrored pairs, four tungsten blocks of 225 g.** Tungsten is dense enough that a 225 g block is only 6 mm
  thick, so the blocks fit inside an 11 mm deck.
* **Roll pair (red):** slides sideways across the deck centre, 22 → 81 mm from the centreline. The blocks and their
  rails are curved to the concave, so each block's travel is a rotation about the concave's centre of curvature.
  Moving the pair out raises the flip-axis inertia and slows the flip; moving it in speeds the flip up. From the park
  point that is **±16 %** of flip speed.
* **Yaw pair (blue):** slides along the centreline between the trucks, 71 → 196 mm. It changes the pitch and yaw
  inertia by **±8 %**: on a kickflip it trims the nose tilt, on a tre flip it sets the shove-it speed.
* **Why a cross with a 50/50 split:** the layout came out of a MuJoCo study of several layouts and mass splits over
  kickflips, varial flips and tre flips. Tricks with a shove-it need flip and yaw controlled independently, which
  rules out a diagonal layout. Putting more mass in the roll pair gains a few points on kickflips but loses most of
  the tre flip correction.
* **Park point:** between tricks the weights sit at the point where each pair can speed its axis up or slow it down
  by the same amount. Because inertia grows with distance squared, that point is a little outward of mid-travel.

### Rail-rope drive
* Each pair runs on **one closed rope loop** (Dyneema in PTFE sleeves, routed inside the deck). The two blocks of a
  pair are clamped to opposite strands, so pulling the loop moves them in exact mirror. One motor drives both blocks,
  and the board's centre of mass stays put.
* The loop runs around pulleys to a **10 mm drive pulley** above each truck. A rope loop keeps the motors out of the
  deck's middle, where the board flexes and takes the impacts, and lets one small motor move weights 20 cm away.
* Rope tension carries the weights against the spin: a kickflip's 26 rad/s pulls each roll block outward with about
  8 N.

### Motor and battery placement
* **One motor per pair, in the trucks.** A 16 × 17 mm brushless gearmotor sits in a pod that extends the truck
  baseplate's kingpin boss inboard, with its shaft going up into the deck to the drive pulley. The front pod drives
  the roll loop and the rear pod the yaw loop. The motor goes in the **baseplate, not the hanger**: the hanger pivots
  when you carve, and that would change the rope length.
* **Sized from the simulation:** 30 N of rope pull and 1 m/s of rope speed, which is a full sweep in 65 ms (roll) or
  160 ms (yaw). The gearmotor must not be back-drivable, so a hard pop can't shove the weights.
* **The battery and electronics share the pod:** a 1S LiPo (~400 mAh) and the motor driver with its MCU, beside the
  motor. The mass sits low and over the trucks, where a board already carries its hardware. Only the IMU link
  crosses the deck.
* By a rough energy estimate, one correction uses a few joules, so a charge covers hundreds of tricks. Gearmotor
  and driver losses still need to be measured.

More views and cross-sections: [doc/model_views.png](doc/model_views.png), [doc/sections.png](doc/sections.png).
Every dimension, mass and modelling assumption: [technical reference §2–3](doc/TECHNICAL.md#2-what-is-modelled).

## 4. Software

### ROS 2 node graph

```mermaid
flowchart LR
    subgraph GZ["Gazebo Harmonic (gz sim)"]
        PF["PopFlick system plugin<br/>pop, front-foot flick, catch,<br/>tre-flip free start"]
        IMU["IMU sensor 1 kHz"]
        CM["gz_ros2_control<br/>controller_manager"]
        JSB["joint_state_broadcaster"]
        WC["weight_controller<br/>JointTrajectoryController<br/>(effort = rope force, PID)"]
        CAM["slow-motion camera 300 fps"]
        CM --- JSB
        CM --- WC
    end
    BR["ros_gz_bridge<br/>parameter_bridge"]
    RSP["robot_state_publisher"]
    FC["flip_controller.py<br/>phases · trick · goal · control"]
    TA["trick_analyzer.py<br/>attempt reports"]
    RA["run_attempt.py<br/>attempt runner + recorder"]
    RC["record_camera.py"]

    IMU -->|/imu| BR
    PF <-->|/pop_flick/*| BR
    CAM -->|/slowmo/image| BR
    BR -->|/imu| FC
    BR -->|/imu| TA
    BR -->|/imu, /pop_flick/events, truth, foot| RA
    BR -->|/slowmo/image| RC
    JSB -->|/joint_states| FC
    JSB -->|/joint_states| RA
    RA -->|/pop_flick/attempt| BR
    BR -->|/pop_flick/attempt: catch time| FC
    FC -->|/weight_controller/joint_trajectory| WC
    FC -->|/flip_controller/status| TA
    FC -->|/flip_controller/status| RA
    TA -->|/trick_report JSON + PNG slide| OUT[("reports")]
    RSP -->|/robot_description, /tf| GZ
```

`flip_controller.py` and `trick_analyzer.py` are the parts that would run on the board. They only use what the
real board would have: the IMU and the motor encoders (`/joint_states`). Ground truth (`/pop_flick/truth`) is
recorded for checking and never used for control. The one exception is the catch time (see
[limits](#8-limits-and-next-steps)).

### The pipeline, one IMU sample at a time

```mermaid
flowchart LR
    A["IMU<br/>gyro + accel, 1 kHz"] --> B["Phase detector<br/>ready → air → flick → free → catch → landing"]
    A --> C["Attitude<br/>gravity tilt while ready,<br/>then gyro integration"]
    B -->|first 8 ms of free rotation| D["Trick classifier<br/>mean yaw rate: under 8 rad/s = kickflip,<br/>over = tre flip"]
    D --> E["Control goal<br/>flat + nose forward;<br/>heading weight 0.3 / 1.0"]
    C --> F["Angular momentum<br/>L = R · I(u) · ω, averaged"]
    E --> G["Every 10 ms: predict the landing<br/>for the planned weight positions<br/>(torque-free, C, 0.3 ms)"]
    F --> G
    G --> H["Gauss-Newton step<br/>on both pair positions"]
    H --> I["ros2_control PID<br/>→ rope force ≤ 30 N"]
    I -->|weights move| A
    B --> J["Trick analyzer → report"]
    C --> J
```

**Phases from the IMU** (`scripts/trick_analysis.py`):

| Phase | What the IMU sees |
|---|---|
| Take-off (pop) | the accelerometer leaves 1 g: a spike, then free fall; a tre flip leaves the feet already spinning (> 12 rad/s) |
| Flick | an accelerometer spike: the front foot |
| Free rotation | the roll rate goes **flat** for 5 ms: nothing is touching the board any more |
| Trick | mean \|yaw rate\| over the first 8 ms of free rotation |
| Catch | a spike or an abrupt stop within 0.6 s of the pop |
| Landing | an impact, or back to a steady 1 g |

**Control** (`scripts/flip_control.py`, the same code in MuJoCo and in the ROS node). In the air the angular momentum
**L** is constant. The weights' positions *u* set the inertia **I(u)** (a table computed from the model), and the
board turns at **ω = I(u)⁻¹ Rᵀ L**. Every 10 ms the controller:
1. estimates **L** from the gyro, the attitude and the measured weight positions (averaged since the feet left);
2. integrates the torque-free motion to the catch for the current plan and for two nudged plans, including how fast
   the motors can move the weights;
3. takes one Gauss-Newton step on both pair positions. The aim is to land flat and nose forward, with the heading
   weighted for the trick: 0.3 for a kickflip, 1.0 for a tre flip, where the yaw pair sets the shove-it;
4. sends the result as a trajectory to the ros2_control PID, which turns it into rope force.

The prediction runs in C (`src/flip_predictor.c`, loaded with ctypes; numpy fallback), so a plan takes 0.3 ms and
the loop keeps up with the 1 kHz IMU. The plan freezes 12 ms before the catch, and the weights return to park
afterwards.

**Feedback** (`trick_analysis.advice`, `scripts/trick_report.py`). The report compares the attitude at the catch
with flat, splits the error into flip, nose and heading, and turns each part into one instruction a skater can
follow. With correction on, it uses the controller's first prediction, so the advice is about *your* attempt, not the
one the weights rescued.

### Where it goes next: classification and feedback at scale

The simulation contains the **real-time layer**: everything that must happen inside one trick. The full product adds
two slower layers that learn from many tricks and many skaters:

```mermaid
flowchart LR
    subgraph BOARD["On the board (real time, MCU)"]
        S["IMU 1 kHz"] --> P["phase detection"] --> K["trick classifier<br/>(small quantised network)"] --> CT["weight control"]
        P --> LOG["attempt log"]
    end
    subgraph PHONE["Phone app (seconds)"]
        LOG -->|BLE| R["attempt report<br/>+ optional phone video, synced"]
        R --> TAG["skater confirms / labels<br/>the trick"]
    end
    subgraph CLOUD["Cloud (hours to days)"]
        DB[("attempt database<br/>IMU + labels + outcomes")]
        TR["train trick classifiers<br/>and per-skater models"]
        CATCH["catch-time prediction<br/>from the skater's history"]
        COACH["AI coach<br/>advice grounded in the metrics"]
        DB --> TR
        DB --> CATCH
        DB --> COACH
    end
    TAG --> DB
    R --> DB
    TR -->|over-the-air model update| K
    CATCH -->|per-skater catch-time model| CT
    COACH -->|session summary, drills| PHONE
```

* **Trick classification.** Today a single threshold on the yaw rate separates kickflips from tre flips, and it was
  right on all 120 recorded attempts. A real board will meet heelflips, varial flips, hardflips, 360 flips and pop
  shove-its, in four stances (regular, goofy, nollie, fakie). The plan:
  * **On the board:** a small, quantised sequence model (a 1-D CNN or a tiny transformer) over the first 10–20 ms
    of free rotation. Control has to know the trick before the board has turned 30°.
  * **In the cloud:** larger models over whole attempts score the details: pop timing, flick direction, foot drag,
    clean or sketchy catch.
  * **Training data:** labels come from the skater confirming the trick in the app, plus semi-supervised learning
    on the unlabelled bulk.
  * **Updates:** new tricks ship to the board over the air.
* **Catch-time prediction.** The controller needs to know when the feet will come down. The simulation gives it the
  true catch time, scattered with σ 15 ms between attempts. On the real board this comes from a **per-skater model**
  trained on the skater's own successful attempts, then refined by the first milliseconds of IMU data from each new
  attempt. This is the biggest open piece.
* **Feedback.** The cloud keeps each skater's history and anonymised statistics across skaters:
  * **Population comparison:** "skaters who fixed this miss did X".
  * **AI coach:** a language model writes the session summary and suggests drills. Its input is the computed metrics,
    and it may not invent numbers. Every claim traces back to measured attempts, like the notes on the summary slide.
  * **Video sync:** the phone camera is matched to the IMU timeline, so the coach can point at the exact frame where
    the flick went wrong.
* **Privacy.** Processing runs on the board and phone first, and uploading is opt-in. Federated training is an option
  for skaters who don't want their raw data to leave the phone.

## 5. Simulation: how it was built

Two simulators, each used for what it is good at:
* **MuJoCo** is fast and scriptable from Python. It ran the design studies, the optimisations and the thousands of
  Monte Carlo attempts.
* **Gazebo + ROS 2** run the system as it would run on the board: sensors, ros2_control, topics and separate
  processes.

Both load **the same URDF**, so a result in one can be checked in the other.

1. **Can moving mass steer a flip at all?** A first MuJoCo study compared weight layouts (cross vs diagonal) and
   mass splits over kickflips, varial flips and tre flips, with sloppy flicks and uncertain catch times. Result: a
   cross of two independent pairs with a 50/50 split.
2. **A real board, as code.** `tools/generate_model.py` builds the deck, trucks, wheels, weights, rails, ropes and
   pods as meshes. The deck is measured from an open-source deck outline and mold; the trucks are Indy-139 class.
   The script also writes each part's mass and inertia into the URDF/xacro. MuJoCo checks the result: the inertia
   is within 1 % of the design study.
3. **Into ROS 2 and Gazebo.** ros2_control drives the weights through a JointTrajectoryController. A URDF can't hold
   a closed rope loop, so each loop is a mimic joint (an inextensible rope moves exactly like that). The motor is
   modelled as a force-limited PID. A zero-g world comes first: rotation about the centre of mass doesn't depend on
   gravity.
4. **The pop and the flick (MuJoCo).** A physics study of the trick itself:
   * **Pop:** the tail strikes the ground, and the board leaves it rising and pitching nose-up.
   * **Front foot:** a springy leg with friction on the real deck surface.
   * **Search:** differential evolution finds a foot path that produces a clean kickflip. Then 300 scattered attempts
     give the error budget the weights must absorb.

   <img src="doc/flick_filmstrip.png" width="100%" alt="Pop and flick, MuJoCo">

5. **The same physics in Gazebo.** The `PopFlick` system plugin (C++) runs a whole attempt: hold, pop, flick, catch.
   It uses a one-step velocity impulse and a C++ port of the deck surface, which matches the Python surface to
   1e-15 m. It reproduces the MuJoCo flick: 1.8° vs 1.7° from flat at the catch.
6. **Controller: design in MuJoCo, deploy in ROS 2.** The controller core is plain Python, tuned on hundreds of
   MuJoCo attempts in minutes. The ROS 2 node imports the same file. In Gazebo it runs from the IMU alone, with the
   motors' real force limits and the weights' own dynamics in the loop.
7. **The trick analyzer**, checked against Gazebo's ground truth:
   * phase times within 1–2 ms;
   * error from flat within 2–3° of the truth (median under 1°);
   * verdict right in 39 of 40 attempts, for both kickflips and tre flips.
8. **Tre flips and the classifier.** The two feet's work before and during a tre flip's pop is not modelled. Instead,
   the attempt starts when the feet leave the board, with the same one-step impulse giving the spin; from there it
   runs like a kickflip. The yaw-rate classifier picks the goal.
   * Moving the prediction to C made the node fast enough. In numpy it fell behind the IMU on tre flips and lost its
     attitude estimate.
9. **Filming.** A Gazebo camera renders 300 frames per simulated second, headless. `tools/compose_demo.py` lines
   the frames up with the IMU and controller logs by simulation time, and draws the foot, the trick and the weights.

## 6. Results

The same scattered attempts, with the correction off and on. Pop strength, flick, spin, start attitude and catch
time (σ 15 ms) all vary. A landing counts if it is within 20° of flat.

| | Landed: off → on | Median error: off → on |
|---|---|---|
| Kickflip, MuJoCo, 300 attempts (ideal sensing) | 24 % → **75 %** | 33° → **11.5°** |
| Kickflip, Gazebo, 20 attempts (IMU only) | 6/20 → **18/20** | 24° → **8.6°** |
| Tre flip, MuJoCo, 300 attempts (ideal sensing) | 17 % → **86 %** | 38° → **5.8°** |
| Tre flip, Gazebo, 20 attempts (IMU only) | 6/20 → **16/20** | 33° → **7.8°** |

The weights remove most of the **flip** error: on kickflips the median goes from 28° to 4°. What's left is mostly
nose tilt, which the yaw pair can only trim, and attempts so far off that the correction saturates. Classifier:
120/120 right (80 kickflips at most 3.7 rad/s, 40 tre flips at least 13.0 rad/s).

## 7. Run it

Ubuntu 24.04 (WSL2 works) with ROS 2 Jazzy and Gazebo Harmonic:

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
                 ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/<you>/controlling-a-kickflip.git
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

ros2 launch skateboard_sim pop.launch.py                    # Gazebo + controller + analyzer (+ RViz)
ros2 run skateboard_sim run_attempt.py --solution best      # one kickflip; report in ~/skateboard_reports
ros2 run skateboard_sim run_attempt.py --trick tre_flip     # one tre flip
ros2 run skateboard_sim run_attempt.py --random 20 --control both                  # scattered kickflips, off vs on
ros2 run skateboard_sim run_attempt.py --trick tre_flip --random 20 --control both
```

MuJoCo studies (outside ROS; `pip install numpy scipy mujoco trimesh manifold3d shapely matplotlib`):
`python3 tools/mc_control.py --n 300` (kickflips) and `python3 tools/tre_flip.py --mc 300` (tre flips).
Videos, filming, the model generator and every other tool: **[technical reference](doc/TECHNICAL.md)**.

```
├── src/            PopFlick Gazebo plugin (C++), landing predictor (C)
├── scripts/        ROS 2 nodes: flip_controller, trick_analyzer, run_attempt, record_camera, ...
├── tools/          model generator, MuJoCo studies, video composer, figures
├── urdf/ meshes/   the board (generated)
├── worlds/ launch/ config/
└── doc/            videos, GIFs, reports, figures, TECHNICAL.md
```

## 8. Limits and next steps

* **The catch time is given to the controller.** Each attempt's true catch time is scattered (σ 15 ms) and passed
  in. Predicting it from the skater's history and the first IMU samples is the next study, and it needs real
  recorded attempts.
* **The rope is rigid in the model.** Rope stretch, pulley friction and the pop's jolt on the weights are not
  modelled yet. The next model step is a spring-damper rope with the line's datasheet stiffness.
* **Truck geometry is estimated.** The pivot angle and the baseplate shape need measuring on a real truck. The
  composite deck needs a strength analysis (FEA).
* **Tre flip foot work is not modelled.** Those attempts start once the feet are off the board.
* **The performance summary uses made-up sample data** and is labelled as such.
* **Next:** build the deck and one weight pair, log real pops and flicks with an IMU, and replace the simulated
  pop numbers with measured ones.

## License

MIT (see [LICENSE](LICENSE)). The deck outline comes from
[Open-Source-Skateboards/Deck-Shapes](https://github.com/Open-Source-Skateboards/Deck-Shapes) (MIT,
`tools/LICENSE_deck_outline_MIT`).
