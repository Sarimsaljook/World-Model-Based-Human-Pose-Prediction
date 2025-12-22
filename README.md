# Pose World Model 

This repository implements a world model based human pose forecasting system.
Instead of predicting future joint coordinates directly the model learns a latent
state space dynamics model and performs latent rollouts to forecast future poses.

The system demonstrates that treating pose forecasting as a world modeling problem
yields much more stable and physically consistent long horizon predictions than traditional
sequence to sequence models.

---

## Key Features

- **Latent world model**
  - Explicit latent state `z_t`
  - Learned transition dynamics `z_{t+1} = f(z_t)`
  - Multi Step rollout in latent space

- **Graph based pose encoder**
  - Skeleton Aware GCN over MediaPipe joints
  - Kinematic consistency preserved

- **Physically grounded losses**
  - MPJPE
  - Velocity consistency
  - Bone-length stability
  - Smooth acceleration regularization

---