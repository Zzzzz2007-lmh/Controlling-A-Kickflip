# Technical reference — `skateboard_sim`

The overview is in the [README](../README.md). This page has the details: how to run every part, what is modelled
and how, and the numbers behind the results. Paths are relative to the repository root.

ROS 2 **Jazzy** + **Gazebo Harmonic** (Ubuntu 24.04 / WSL2). For Lyrical + Jetty replace `jazzy` with
`lyrical` in the apt names; nothing else should need to change.

![model](model_views.png)
![sections](sections.png)

## 1. Install, build, run

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
                 ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/<you>/controlling-a-kickflip.git     # the ROS 2 package is the repository root
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

| What | Command |
|---|---|
| Look at the model, move the joints with sliders (RViz only) | `ros2 launch skateboard_sim display.launch.py` |
| Gazebo + ros2_control + RViz (zero-g flip world) | `ros2 launch skateboard_sim sim.launch.py` |
| Move the weight pairs (−1 in … 0 home … +1 out) | `ros2 run skateboard_sim move_weights.py --roll 1 --yaw -1 --time 0.15` |
| Flick the board | `ros2 run skateboard_sim flick.py kickflip` (or `varial_flip`, `tre_flip`) |
| A sloppy flick | `ros2 run skateboard_sim flick.py tre_flip --roll-scale 1.08 --yaw-scale 0.92` |
| Watch | `ros2 topic echo /imu`, `ros2 topic echo /joint_states`, `ros2 control list_controllers` |
| Pop + flick world (gravity, foot, recording) | `ros2 launch skateboard_sim pop.launch.py` (section 6) |
| One recorded kickflip attempt | `ros2 run skateboard_sim run_attempt.py --solution best` |
| 50 random attempts | `ros2 run skateboard_sim run_attempt.py --random 50` |
| Each attempt without, then with, weight correction | `ros2 run skateboard_sim run_attempt.py --random 20 --control both` (section 7) |
| Attempt reports (IMU only) | written live by `trick_analyzer.py` to `~/skateboard_reports/`; from a CSV: `ros2 run skateboard_sim trick_report.py attempt_001.csv` (section 8) |

Flick a freshly launched, still board (relaunch between flicks). In the zero-g world the board spins in
place; gravity does not change rotation about the centre of mass, so this is the same flip as in real air.

## 2. What is modelled

| Part | Model | Source |
|---|---|---|
| Deck outline | 8.0" × 31.5" popsicle, 14" wheelbase, 6⅝" nose/tail | open-source DXF (MIT) |
| Kicks | flat to ±255 mm, 70 mm radius into a straight 20° kick, both ends | measured from open-source mold |
| Concave | circle R = 476.5 mm (10.8 mm deep at the rail), full to ±180 mm, faded out by ±255 mm | measured from open-source mold |
| Deck build | 11 mm hollow composite: 1.5 mm top skin, 1.0 mm bottom skin; hollow channels for both weight pairs, drive-pulley pockets, rope conduit along the right edge; brass bolt inserts | design |
| Bolt pattern | new-school 54.0 × 41.3 mm, holes 4.76 mm, #10-32 bolts + lock nuts | DXF / spec sheets |
| Trucks | Indy 139 class: 203.2 mm axle, 139 mm hanger, 55 mm baseplate→axle, 8 mm axle, kingpin + 2 bushings + nut | spec sheets; **pivot angle 50° and boss/pivot positions are ESTIMATES** |
| Motor pods | kingpin boss extended inboard into a housing: vertical brushless gearmotor (shaft up into the deck to the drive pulley), 1S LiPo, driver/MCU; front pod drives the roll pair, rear pod the yaw pair | design |
| Wheels | 52 × 32 mm, 15.5 mm contact patch, two 608 bearings + spacer, free-spinning joints | spec sheets |
| Roll pair | 2 × 225 g tungsten, 60 × 32.4 × 6.0 mm, **curved to the concave**, sliding on curved rails across the centre, 22→81 mm from the centreline | design study v2 |
| Yaw pair | 2 × 225 g tungsten, 81 × 24 × 6.0 mm, on straight rails along the centreline (between the bolts), 71→196 mm from the centre | design study v2 |
| IMU | 20 × 20 mm board in the free square at the centre of the cross, Gazebo IMU sensor at 1 kHz with noise | design |
| Total | **2.750 kg** (deck 0.745, each truck 0.370, each wheel 0.090, weights 4 × 0.225) | |

Mass properties come from the meshes (each part uniform density, scaled to its target mass) — see
`urdf/generated_properties.xacro`. Whole-board inertia about the centre of mass with the weights at home:
roll 0.00785, pitch 0.0849, yaw 0.0891 kg·m². This is within 1 % of the MuJoCo design study.

**Roll weights on a curve:** the concave is a circle, so sliding along a curved rail is exactly a rotation
about a line parallel to the board, 476.5 mm above the deck centre. The roll joints are therefore
**revolute** joints placed there (`roll_weight_left_joint`), and the rope travel is R × angle.

**Collisions** are simple boxes and cylinders (flat deck + two kicks, baseplate/pod, hanger, wheels); the
detailed meshes are visuals only. That keeps contacts fast and stable for later landing tests.

## 3. How the rope ("control line") is modelled

The real mechanism is a closed rope loop per pair: one motor pulls the loop, one weight is clamped to the
strand going one way and its partner to the strand coming back, so the two always move in mirror.

1. **Kinematics — exact.** A URDF can't contain a closed loop, so the loop becomes a
   **mimic joint**: `roll_weight_right_joint = −1 × roll_weight_left_joint`,
   `yaw_weight_rear_joint = +1 × yaw_weight_front_joint`. That is exactly what an inextensible rope does.
2. **Forces — approximate.** In Gazebo the mimic is enforced by an extra velocity servo on the follower
   joint (that is how gz_ros2_control implements it), not by tension in a real rope. So one 30 N motor is
   represented as **15 N on each weight** (effort limits in the URDF); together that is the same 30 N.
   The motor itself is the trajectory controller: rope force = p·(position error) + d·(velocity error),
   clamped to 15 N — the same motor model the design study used.
3. **Looks — exact.** The rope's *path* never changes (only the clamp points on it move), so the loops,
   pulleys, PTFE-sleeved strands that follow the concave and the drive pulleys are drawn as fixed
   geometry in the deck (orange/white in the pictures).

What this does **not** capture yet: rope stretch, pulley friction, and the pop yanking the weights. To add
them, replace the rigid coupling with a spring–damper between a "motor carriage" and each weight
(stiffness = rope EA / length, from the line's datasheet). That needs either a small custom
ros2_control hardware plugin or a Gazebo system plugin; the MuJoCo side can do it with tendons. It is the
natural next step once we know the rope and the pop acceleration.

## 4. How the flick works

Gazebo has no "start with this spin" setting, so `flick.py` applies a torque for **one 1 ms physics step**
through Gazebo's ApplyLinkWrench system: torque × 1 ms = the angular momentum of the flick, I × ω.
`config/flicks.yaml` holds the board inertia and the clean release spins for each trick. In MuJoCo, this
one-step impulse lands within 0.6° of setting the spin directly.

Clean release spins (rad/s, roll / pitch / yaw) with the weights at home:
kickflip 21.0 / −0.1 / 0 (0.30 s), varial flip 16.7 / 6.0 / 7.1 (0.33 s, lands with its inherent ~18° nose
tilt), tre flip 21.4 / 4.5 / 16.3 (0.36 s).

## 5. Pop and front-foot flick: the physics study (MuJoCo)

Tools in `tools/`, run outside ROS with MuJoCo on the same URDF:
`pop_flick.py` (the simulator), `search_flick.py` (finds the inputs), `robust_flick.py` (scatter test),
`plot_flick.py` (figures `doc/flick_timeline.png`, `doc/flick_filmstrip.png`). The same physics runs in Gazebo:
see section 6.

**Set-up.** t = 0 is the moment the board leaves the ground, with the tail tip on the ground and the deck at the
tail-strike angle (34.3° nose up). The CoM rises at `v0` = 5.0 m/s and the board pitches nose-up at `w0` = 5 rad/s.
Gravity is on; the weights are held at the park point by their motors (one 30 N motor per pair; see section 7). At `delay` = 0.05 s the
front foot touches the top of the deck at the start point (x forward, y left, metres from the deck centre). It then
moves at `vh` horizontally, at angle θ from the centreline (+ = toward the right edge), and at `vz` vertically. Both
speeds are relative to the falling board, and the foot also falls under gravity. The foot is a point on a springy
leg (5 kN/m) with grip friction μ = 1 on the real deck surface. Contact ends when the foot slides off the edge or
lifts away. The catch is at T = 0.30 s.

**Score.** At the catch: the board is flat and facing forward, has made exactly one roll, has gained no height from
the foot, and is still under the feet (horizontal drift, penalised at 8 cm). Search: differential evolution
followed by Nelder–Mead.

| case | vh m/s | vz m/s | θ ° | start mm | error | rolls | pitch | heading | Δh cm | drift cm | peak N |
|---|---|---|---|---|---|---|---|---|---|---|---|
| All free (`best`) | 0.85 | -3.28 | -11.0 | (267, -77) | 2° | 0.99 | +0° | -1° | -37 | 5 | 321 |
| θ = 30°, start free (`theta30`) | 0.50 | -4.32 | 30.0 | (300, -80) | 3° | 0.99 | -0° | -3° | -28 | 9 | 291 |
| Start as sketch, θ free | 5.00 | -3.08 | 80.0 | (130, +10) | 82° | 0.76 | -38° | -74° | -45 | 59 | 367 |
| Exactly the sketch | 2.64 | +0.50 | 30.0 | (130, +10) | 62° | 0.10 | +0° | -34° | +3 | 59 | 231 |

Δh is the height relative to the no-flick ballistic path. Pitch and heading are at the catch.
The named flicks are in `config/flick_solutions.yaml`.

What it means:
* **A centre start can't flip the board.** A point pushing near the centreline mostly levels the pitch and pushes
  the board forward; it reaches the edge too late to start the roll. The working flick starts **on the right edge,
  at the start of the nose kick**, pushes that edge down and slides forward off it.
* With θ = 30° the board also flips (5° off, mostly yaw from the sideways drag).
* **No floating:** the flick always removes height. Levelling the 5 rad/s pitch and starting the roll both need a
  downward push; the board ends 28–37 cm below its no-flick path and is still rising at only 0.5–0.9 m/s at the catch
  (2 m/s without the flick).
* With the default `v0` = 5 m/s the CoM would rise 1.06 m by 0.3 s without the flick and still be rising at 2 m/s.
  This is higher than a typical ollie; measured pop values will shift the answer.
* The roll after this flick is about **26 rad/s**. The spin pulls each roll weight outward along its rail with
  about 8 N at home (16 N for the pair, ~25 N at the outer stop), within the pair's 30 N motor.
* **Robustness** (300 runs; 1σ scatter: 10 ms timing, 0.25 m/s pop, 0.5 rad/s pop spin, 7 % foot speeds, 4° foot
  angle, 1 cm foot placement; catch time fixed): landable (< 20° off, roll within ±0.1, drift < 20 cm) in
  33 % of runs for the best flick and 29 % for the 30° flick. No
  single input dominates: ±15 ms of timing gives about 28°, ±1 rad/s of pop spin 22°, ±10 % of foot down-speed 22°,
  ±2 cm of foot placement 25–48°. This is the error budget the in-board weights would have to correct.

```bash
python3 tools/search_flick.py            # all four cases (~7 min on 2 cores); also writes config/flick_solutions.yaml
python3 tools/robust_flick.py free theta30
python3 tools/plot_flick.py
```

## 6. Pop and flick in Gazebo (`pop.launch.py`)

![IMU](gazebo_imu_trace.png)

The `PopFlick` Gazebo system (`src/pop_flick_system.cpp`, built into `libPopFlick.so`) runs a whole attempt in the
pop world (`worlds/pop_world.sdf`: gravity, ground, physics at 0.2 ms, a red sphere showing the foot):

| phase | what happens | IMU signature |
|---|---|---|
| ready | the deck is held at the tail-strike pose (like the back foot on the tail) for `hold` s | 1 g, tilted 34° |
| pop | in one step every link gets the rigid-body velocity: CoM up at `v0`, nose-up `w0` | huge spike, then ≈ 0 (free fall), gyro y = −w0 |
| flick | the front foot presses on the exact deck surface (same law as the MuJoCo study) | ~100 m/s² spike, gyro x ramps up |
| free | the board spins on its own; the weights may act through ros2_control | gyro x ≈ 26 rad/s; ~7 m/s² from the IMU sitting ~2 cm above the CoM |
| catch | scored at `T`; if within 45° of flat the "feet" level it and stop the spin in ~40 ms | spike, gyro → 0 |

It reproduces the MuJoCo results (weights parked): best flick 1.8° / 0.994 rolls / −37 cm / 5 cm drift in Gazebo
versus 1.7° / 0.994 / −37 cm / 5 cm in MuJoCo.

```bash
ros2 launch skateboard_sim pop.launch.py                       # Gazebo GUI + RViz (rviz:=false to skip)
ros2 run skateboard_sim run_attempt.py --solution best         # one attempt, recorded
ros2 run skateboard_sim run_attempt.py --solution best --vh 2.4 --T 0.31   # change any input
ros2 run skateboard_sim run_attempt.py --no-flick              # pop only
ros2 run skateboard_sim run_attempt.py --random 50 --seed 1    # 50 attempts, normal scatter
```

`run_attempt.py` writes `~/skateboard_runs/<time>/attempt_NNN.csv` (1 kHz: time since the pop, phase label, IMU
gyro and accelerometer, true pose and velocities, foot force and position, weight positions) and `summary.csv`
(inputs and result per attempt, including flip and shove-it turns). `--settle 0.05` ends an attempt soon after the
catch hold (saves rendering time when filming).
`python3 tools/plot_attempt.py attempt_001.csv out.png` draws the IMU with the phases, as above.
The scatter for `--random` is in `config/attempt_distribution.yaml` (pop speed and spin, flick timing, foot speeds,
angle and placement, **catch time**). 20 random attempts in Gazebo: 14 caught, 2 clean (< 20°); the catch-time
scatter (σ 15 ms ≈ 20° of roll at 24 rad/s) costs the most, which is what catch-time prediction is for.

**Tre flips (`--trick tre_flip`).** A tre flip's foot work (both feet, starting before the pop) is not modelled.
The attempt starts when the feet have left the board: the deck is held in the air at the feet-off attitude, then
one step gives every link the rigid-body velocity of a spinning board (the same 1-step impulse as the pop), and from
there it is the same as a kickflip (free rotation, catch at `T`, landing). The nominal start is in
`config/tre_flip.yaml` (solved by `tools/tre_flip.py --solve` so that, with the weights parked, the board lands
flat and nose forward after one flip and one 360 shove-it): deck 2° nose up, centre of mass 0.45 m up and rising at
1.62 m/s, spin (23.1, 8.1, 16.7) rad/s in deck axes, catch at 0.33 s; its `sigma:` block scatters the spin (6–8 %),
the start attitude, the rise and the catch time (σ 15 ms) for `--random`.

```bash
ros2 run skateboard_sim run_attempt.py --trick tre_flip                          # the nominal tre flip
ros2 run skateboard_sim run_attempt.py --trick tre_flip --random 20 --control both
ros2 run skateboard_sim run_attempt.py --trick tre_flip --wz 15 --T 0.35         # change any input
```

Topics (bridged by `config/bridge_pop.yaml`): `/pop_flick/attempt` (`std_msgs/String`, `"key=value ..."`: `id v0 w0
delay T hold vh vz theta xs ys mu flick catch settle`; a tre flip sends `start=free wx wy wz cvx cvy cvz roll pitch
yaw z T`), `/pop_flick/events` (`ready`, `launch`, `foot_on`, `foot_off`,
`catch` with the result, `done`), `/pop_flick/truth` (`nav_msgs/Odometry`: deck pose; twist = CoM velocity and
deck angular velocity, both in the world frame), `/pop_flick/foot` (`WrenchStamped`, world frame), `/pop_flick/foot_pose`,
`/imu`. Without ROS: `gz topic -t /pop_flick/attempt -m gz.msgs.StringMsg -p 'data: "vh=0.846 vz=-3.280 theta=-10.98 xs=0.267 ys=-0.077"'`.

**Slow-motion video.** `worlds/pop_world_camera.sdf` adds a fixed camera that renders 300 frames per simulated
second on `/slowmo/image`; `record_camera.py` saves them as JPEGs named by simulation time (Gazebo only renders a
camera while something subscribes, and the recorder is that subscriber):

```bash
SH=$(ros2 pkg prefix skateboard_sim)/share/skateboard_sim
ros2 launch skateboard_sim pop.launch.py rviz:=false world:=$SH/worlds/pop_world_camera.sdf bridge:=$SH/config/bridge_pop_camera.yaml
ros2 run skateboard_sim record_camera.py --out /tmp/frames &       # start before the attempt
ros2 run skateboard_sim run_attempt.py --solution best --out /tmp/run
kill %1 && tools/make_video.sh /tmp/frames kickflip.mp4 30          # 30 fps = 10x slow motion
```
Without a GPU add `gz_flags:="-s --headless-rendering"`. While the camera renders, simulated time runs much slower
than real time (the controllers are given 60 s to start). In the GUI, Gazebo's own video button also works.

Modelling notes: the deck surface in the plugin is a C++ port of the Python one, checked to 1e-15 m
(`deck_surface_check config/pop_geometry.txt`); regenerate `config/pop_geometry.txt` with
`tools/export_pop_geometry.py` after changing the deck. Physics runs at 0.2 ms because the grip friction is a stiff
force law; ros2_control still runs at 1 kHz.

## 7. Weight-shift correction (`flip_controller.py`)

![demo](correction_demo_still.png)
![tre flip](treflip_demo_still.png)

Four demo videos (Gazebo, 10x slow motion, 30x while the front foot is on the board; renders without and with
correction from the start to the landing, the trick the IMU identified, the IMU, the weights from above and their
target vs actual position; the camera follows the board up and down):
* `doc/kickflip_demo1_big_correction.mp4`: a kickflip that over-rotates and misses by 60° (not caught) lands 8° off
  with the correction (roll pair fully out for 220 ms). The front foot is ringed and its push drawn as an arrow.
* `doc/kickflip_demo2_fine_correction.mp4`: a near miss (15°) trimmed to 1°; the weight plot is zoomed to show the
  controller re-planning in small steps and the motor PID settling.
* `doc/treflip_demo1_big_correction.mp4`: a tre flip that would land 71° off (not caught) lands 10° off: the roll
  pair slows the flip, the yaw pair speeds up the shove-it.
* `doc/treflip_demo2_fine_correction.mp4`: a tre flip caught 18° off trimmed to 3°.

**What the weights can do.** Nothing in the air can twist the board, so its angular momentum is fixed; the weights
only change the inertia, and with it how fast the board turns. From the park point (`config/inertia_map.yaml`) each
pair can speed its axis up or slow it down by the same amount: roll ±15.8 % (roll pair), pitch ±8.2 % (yaw pair)
with the 225 g blocks (±10.3 % / ±5.5 % with the earlier 112.5 g blocks). After a kickflip flick that is roughly
±50° of roll and ±3° of nose tilt. The park point is a little outward of the
middle of travel because inertia grows with distance squared. The motors move at most 1 m/s of rope (a full sweep:
about 70 ms roll, 140 ms yaw).

**How it corrects.** `scripts/flip_control.py` (no ROS; used by both the ROS node and the MuJoCo tests):
1. Phases from the accelerometer: ready (~1 g) → air (~0 g after the pop) → flick (spike) → free (spike over). A
   tre flip starts free: a spin no board under the feet can have, without a foot spike.
2. Attitude: tilt from gravity while ready, then the gyro is integrated.
3. **Which trick, and so which goal.** In the first 8 ms of the free rotation the mean |yaw rate| from the gyro
   (body z) says which trick it is: a kickflip spins almost only about the deck's long axis (about 3 rad/s of yaw
   from the leftover wobble), a tre flip adds the 360 shove-it (about 15 rad/s); the threshold is 8 rad/s
   (`trick_analysis.classify`). The target is flat and nose forward for both (a 360 shove-it ends nose forward too);
   what changes is the weighting: for a kickflip the heading counts 0.3 (the yaw pair mostly trims the nose), for a
   tre flip it counts fully, because the yaw pair now sets the shove-it rate (`flip_control.GOALS`). This first
   classifier is deliberately simple; more tricks (varial flip, hardflip, ...) will need more of the free rotation
   and better methods. On the recorded Gazebo attempts it is right every time: 80/80 kickflips (|yaw rate| at
   most 3.7 rad/s) and 40/40 tre flips (at least 13.0 rad/s).
4. Then, every 10 ms: estimate the angular momentum (gyro × inertia at the measured weight positions),
   predict the attitude at the catch for the planned weight positions by integrating the torque-free motion
   (accurate to ~0.2° against the simulator), and take one Gauss-Newton step on both pair positions to bring the
   predicted landing to flat and nose forward. The motors' PID (ros2_control) tracks the result.
5. After the catch the pairs return to park.

The prediction runs in C (`src/flip_predictor.c`, loaded by `flip_control.py`; numpy fallback with the same maths):
one plan takes 0.3 ms with 2 ms steps instead of 8 ms in numpy, so the controller node keeps up with the 1 kHz IMU
while Gazebo shares the CPU (in numpy it fell behind on tre flips, dropped IMU samples and lost its attitude).

The catch time comes from the attempt (the "oracle"): each attempt's true catch time, scattered like the rest
(σ 15 ms). Predicting it from past attempts and the post-flick IMU is a separate study.

**Results** (the same scattered attempts with the correction off and on):

| | landable (< 20°) off → on | median error off → on |
|---|---|---|
| kickflip, MuJoCo, 300 attempts, ideal sensing | 24 % → 75 % | 33° → 11.5° |
| kickflip, Gazebo, 20 attempts, IMU only | 6/20 → 18/20 | 24° → 8.6° |
| tre flip, MuJoCo, 300 attempts, ideal sensing | 17 % → 86 % | 38° → 5.8° |
| tre flip, Gazebo, 20 attempts, IMU only | 6/20 → 16/20 | 33° → 7.8° |

Kickflip: roll error is almost removed (median 28° → 4° in MuJoCo); what is left is mostly nose tilt, which the yaw
pair can only trim (±3°), and attempts so far off that the correction saturates. Tre flip: flip error median
25° → 0.3°, shove-it (heading) 17° → 2°, nose 8° → 3° (MuJoCo, `python3 tools/tre_flip.py --mc 300`). In Gazebo the
correction leaves a few degrees more than in MuJoCo (the predictor ignores the momentum of the moving weights).

```bash
ros2 launch skateboard_sim pop.launch.py                                 # starts flip_controller.py too
ros2 run skateboard_sim run_attempt.py --random 20 --control both        # each attempt off, then on
python3 tools/mc_control.py --n 300                                      # the MuJoCo comparison (kickflip)
python3 tools/tre_flip.py --mc 300                                       # the same for tre flips
python3 tools/inertia_map.py                                             # rebuild the inertia map + park point
```
`run_attempt.py` also writes `attempt_NNN_control.csv` (the controller's target, measured weight positions and
predicted landing error every 10 ms), and the attempt CSV gains `u_roll`, `u_yaw` (−1 fully in … +1 fully out).

The demo video: record one attempt twice (`--control off`, then `--control on`, same inputs) with the camera world as
above, recording frames into `<run>/frames`, then
`python3 tools/compose_demo.py --off <run_off> --on <run_on> --out demo.mp4 [--focus]` (needs the section 9 Python
packages, plus `opencv-python` and `pillow`; `--focus` zooms the weight plot for small corrections; the video ends
just after the later landing, `--t1` to change; `--stills 0.1,0.3` writes PNG stills instead).

## 8. Trick analyzer and attempt reports (`trick_analyzer.py`)

![report](reports/kickflip_trial_2_report.png)

A separate process that only listens to the IMU (plus, for the "what the weights did" part, the controller's log)
and writes a report slide (PNG, 16:9) and a JSON summary after every attempt. `scripts/trick_analysis.py` holds the
logic; the live controller uses the same phase detector.

**Phases from the IMU** (`PhaseDetector`):
| phase | detected by |
|---|---|
| take-off (the pop) | the accelerometer leaves 1 g: a spike, then free fall (about 0 g); tre flip: the spin itself (over 12 rad/s) |
| flick | a spike in the accelerometer (the foot) |
| end of the flick = start of free rotation | the roll rate goes **flat** (constant angular velocity) for 5 ms; tre flip: spinning with no foot spike for 5 ms |
| trick | mean \|yaw rate\| over the first 8 ms of free rotation: above 8 rad/s a tre flip, below a kickflip |
| catch | a spike, or the spin stopping abruptly; a spike later than 0.6 s after the pop is the board hitting the ground uncaught |
| landing | the end of the free fall (an impact spike, or back to 1 g) |

**Attitude**: tilt from gravity while the board is held, then the gyro is integrated; at the catch this gives the
flip angle, nose pitch, heading and the error from flat. **Success** = caught within 20° of flat.

**Report**: verdict, the trick identified (with the yaw rate it was based on, and the control goal it set), the IMU
with the detected phases, key numbers (pop spin, flick timing and strength, free rotation, catch, landing; for a
tre flip the feet-off attitude and spin, and the flip and shove-it turns) and room for improvement (only things a rider can change on purpose: flick harder or softer and
by about how much, where to pop on the tail, nose and heading errors; never "catch 10 ms later"; for a tre flip a
shove-it that is over or under 360 becomes back-foot scoop advice). With correction on it adds what the weights did:
when they started, the predicted landing without them, how far each pair moved and in which direction, time at the
limit, fine adjustments and how closely they followed their targets, and the rider advice is based on the attempt
as it would have been without the weights.

Tre flips, 40 Gazebo attempts: error from flat within 2.7° of the truth (median 0.8°), verdict right in 39/40.
Kickflips, checked against Gazebo's ground truth on 40 attempts: phase times within 1–2 ms (foot contact, foot leaving, catch),
error from flat within 2.0° (median 1.0°) for caught attempts, verdict right in 39/40 (the miss was at 20.3°).

```bash
ros2 launch skateboard_sim pop.launch.py report_dir:=$HOME/skateboard_reports   # analyzer starts with it
ros2 run skateboard_sim trick_report.py attempt_001.csv --title "My attempt"   # the same report from a recording
```
`doc/reports/` has the reports of the eight trials in the four demo videos (`kickflip_trial_N_report.png`,
`treflip_trial_N_report.png`; trials 1–2 are demo 1 off/on, 3–4 demo 2).

**Future feature: performance summary of a trick.**
![summary](reports/performance_summary_sample.png)
What the app would show after a few sessions of one trick: success rate per session (rider alone and with the
weights), average pop height and catch time, why attempts missed, catch timing against the moment the board was
flattest, and coach's notes drawn from those numbers (for example: most misses are under-rotated flips → pop a little
further back on the tail so the flick has more force). There is no real riding data yet, so the slide is drawn from
a **made-up sample** (`python3 tools/performance_summary.py`, a few lines of statistics, no simulation) and is marked
as such.

## 9. Regenerating the model

```bash
pip install numpy trimesh manifold3d shapely ezdxf mujoco scipy matplotlib
python3 tools/generate_model.py     # meshes/ + urdf/generated_properties.xacro
python3 tools/validate_mujoco.py    # checks the URDF in MuJoCo, writes config/flicks.yaml, doc/model_views.png
python3 tools/draw_sections.py      # doc/sections.png
python3 tools/export_pop_geometry.py  # config/pop_geometry.txt (deck surface for the PopFlick plugin)
python3 tools/inertia_map.py          # config/inertia_map.yaml (inertia vs weight positions, park point)
```
Run `validate_mujoco.py` from a terminal where the workspace is sourced (xacro needs to find the package).
Change dimensions, masses, travel and the estimated truck geometry at the top of `generate_model.py`.

## 10. Status

Tested here in Gazebo Harmonic 8.10 with ROS 2 Jazzy (RoboStack build): both worlds load, the controllers come up,
the pop world reproduces the MuJoCo flicks (section 6), the weight correction runs from the IMU (section 7), and the
camera world renders. You confirmed the zero-g world on your machine.

Things to know:
1. Gazebo logs `Attempting to create a mimic constraint ... physics engine does not support` for the two mirrored
   weights. Harmless: gz_ros2_control keeps them in mirror itself (its own log line says so).
2. Rebuild after updating (`colcon build`): the package has C++ (the PopFlick plugin) and new scripts.
3. Changes in this version: tre flips (`--trick tre_flip`, free start), the yaw-rate trick classifier choosing the
   control goal, trick and shove-it in the reports, the C predictor (`flip_predictor`), demo videos that run to the
   landing and show the flick, the performance-summary slide (sample data), `--settle`, foot position in the CSV.
   Before that: weight blocks 225 g each (board 2.75 kg; blocks 6 mm thick, larger footprint, a little
   less travel; motor PID gains doubled); flick delay 0.05 s; flicks, park point and controller re-solved;
   `trick_analyzer.py` and `flip_controller.py` start with `pop.launch.py` (`analyzer:=false`, `controller:=false`).
4. Estimated parts to measure on a real truck: pivot angle, baseplate footprint, kingpin boss position.
