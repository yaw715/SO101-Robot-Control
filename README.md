# SO101 Robot Control

A robotics learning and control project based on the SO-101 robotic arm, Pinocchio and MuJoCo.

This project aims to implement and study robot kinematics, trajectory planning, dynamics, motion control and advanced control algorithms through both simulation and real hardware experiments.

## Project Goals

### 1. Robot Kinematics
- Forward Kinematics (FK)
- Jacobian Matrix
- Numerical Inverse Kinematics (Damped Least Squares)
- Cartesian Motion Control

### 2. Trajectory Planning
- Cubic Polynomial Trajectory
- Quintic Polynomial Trajectory
- Trapezoidal Velocity Profile
- S-Curve Trajectory Planning

### 3. Motion Control
- MoveJ
- MoveL

### 4. Robot Dynamics
- Inverse Dynamics (RNEA)
- Mass Matrix (CRBA)
- Forward Dynamics (ABA)
- Gravity Compensation Analysis
- Servo Current and Load Feedback Analysis

### 5. Advanced Control
- Admittance Control
- Impedance Control
- Quadratic Programming (QP)
- Model Predictive Control (MPC)

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pinocchio | Robot kinematics and dynamics |
| MuJoCo | Physics simulation |
| NumPy / SciPy | Numerical computation |
| Matplotlib | Visualization |
| LeRobot / Feetech SDK | SO-101 hardware communication |
| OSQP | Quadratic programming |
| CasADi | Optimization and MPC |

## Development Environment

- OS: Windows 11
- Python: 3.12
- Environment Manager: Miniconda

## Getting Started

Create and activate the Conda environment:

```bash
conda create -n so101_robotics python=3.12 -y
conda activate so101_robotics
```

Install Pinocchio and scientific computing dependencies:

```bash
conda config --env --add channels conda-forge
conda config --env --set channel_priority strict

conda install pinocchio=4.1.0 numpy scipy matplotlib pandas pytest ipykernel -y
```

Install MuJoCo:

```bash
python -m pip install mujoco
```

## Robot Models

This project uses the official SO-101 model from:

https://github.com/TheRobotStudio/SO-ARM100

The required SO-101 simulation assets are located in:

`Simulation/SO101`

Download the upstream model repository separately into `third_party/SO-ARM100`.

## Inverse Kinematics

- [x] Position-only IK
- [x] Full-pose IK
- [x] Damped Least Squares
- [x] Joint limit handling
- [x] Position and orientation error verification

## Motion Planning

- [x] MoveJ
- [x] Position-constrained MoveL
- [x] Full-pose MoveL
- [x] Cartesian orientation interpolation
- [x] Joint velocity and acceleration constraints
- [x] Joint jerk constraints

## Dynamics and Control

- [x] MuJoCo actuator configuration
- [x] Position actuator control
- [x] MoveJ trajectory tracking
- [x] Joint tracking error analysis
- [x] Mass matrix calculation
- [x] Gravity calculation
- [x] Nonlinear effects calculation
- [x] Inverse dynamics
- [x] Pinocchio-MuJoCo mass matrix comparison
- [x] Pinocchio-MuJoCo gravity comparison
- [x] Payload dynamics analysis

## Gravity Compensation

- [x] Gravity compensation torque
- [x] RNEA gravity verification
- [x] Gravity torque analysis
- [x] Payload gravity analysis

- [x] Torque actuator model
- [x] Gravity compensation simulation
- [x] Gravity compensation with damping
- [x] External disturbance experiment

- [x] Servo feedback collection
- [x] Current feedback analysis
- [x] Load feedback analysis
- [x] Encoder-to-Pinocchio mapping
- [x] Gravity torque correlation analysis
- [x] Current-torque empirical model

## Admittance Control

- [x] Continuous admittance model
- [x] Discrete admittance model
- [x] Mass parameter analysis
- [x] Damping parameter analysis
- [x] Stiffness parameter analysis

- [x] Admittance3D
- [x] Force filtering
- [x] Force deadband
- [x] Acceleration limitation
- [x] Velocity limitation
- [x] Displacement limitation

## Development Roadmap

- [x] Development environment setup
- [x] Pinocchio robot model
- [x] Forward kinematics
- [x] Jacobian calculation
- [x] Damped Least Squares IK
- [x] Cubic polynomial trajectory
- [x] Quintic polynomial trajectory
- [x] Trapezoidal velocity planning
- [x] S-curve trajectory planning
- [x] MoveJ motion planning
- [x] MoveL motion planning
- [x] MuJoCo actuator tracking
- [x] Robot dynamics and gravity compensation
- [x] Admittance control
- [ ] Impedance control
- [ ] QP optimization
- [ ] MPC

## Project Status

Work in Progress.

This repository is intended for robotics learning, algorithm implementation and experimental research. All algorithms will be developed and validated in simulation before deployment on physical hardware.

