# ROB803 Assignment 03

MuJoCo Menagerie inverse kinematics project with:

- humanoid robot support,
- Go robot support,
- interactive MuJoCo viewer control information shown inside the viewer,
- MP4 video recording support for the interactive viewer,
- batch demo video export.

This repository contains the Python scripts and report files for the **ROB801 tabletop manipulation assignment**.

---
```bash
git clone https://github.com/Grik301/Rob803Assignment3.git
git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

Move into the project directory:

```bash
cd Rob803Assignment3
```

---

## 1. Create and activate environment

```bash
conda create -n frankalogic python=3.12
conda activate frankalogic
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. How to run the script

List all supported robots:

```bash
python run_assignment3.py --list
```

### Humanoid robot demo

Recommended humanoid example:
```bash
python run_assignment3.py --robot g1_29dof --viewer --viewer-step 0.05
python run_assignment3.py --robot g1_with_hands --viewer
```

### Go robot demo

Go robot examples:

```bash
python run_assignment3.py --robot go1 --viewer
python run_assignment3.py --robot go2 --viewer
```

### Headless demo export without MuJoCo viewer

```bash
python run_assignment3.py --robot h1 --viewer
```

## 4. Interactive MuJoCo viewer

### Humanoid viewer

```bash
python run_assignment3.py --robot h1 --viewer 
```

The viewer now shows the control information directly inside the MuJoCo window:

- humanoid robots show hand-target control information,
- Go robots show foot-target control information.

### Viewer keyboard controls

```text
1-4   select active effector
[ ]   cycle active effector
W/S   move target in +X / -X
A/D   move target in +Y / -Y
R/F   move target in +Z / -Z
- / = decrease / increase target step size
V     toggle visual geometry
C     toggle collision geometry
T     toggle target markers
N     reset pose and targets
P     start / stop MP4 viewer recording
```

For humanoid robots, the active effectors are the hands.
For Go robots, the active effectors are the feet.