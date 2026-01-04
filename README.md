# World-Model-Based Human Pose Prediction

This project implements a world model based human pose forecasting system.
Instead of predicting future joint coordinates directly the model learns a latent
state space dynamics model and performs latent rollouts to forecast future poses in the form of SMPL-X body parameters from short observed motion contexts.

The system demonstrates that treating pose forecasting as a world modeling problem
yields much more stable and physically consistent long horizon predictions than traditional
sequence to sequence models.

Traditional human motion prediction focuses on frame-wise pose regression, an approach that often collapses under sensor noise and fails to capture the multi-modal nature of long-horizon intent. This work proposes a fundamental reframing of the problem shifting from pose-fitting to latent-dynamics simulation. This introduces a belief-state world model that defines a Recurrent State-Space Model transition directly over the SMPL-X human body manifold. By aligning the model's internal state with a kinematically constrained semantic space effectively eliminating the capacity leak where models waste representational power on structural reconstruction and measurement artifacts.

This architecture separates perception from agency allowing the model to perform coherent open loop rollouts even during periods of total occlusion or high sensor jitter. It also demonstrates that this causal decomposition enables uncertainty-aware, intent-consistent forecasting that significantly outperforms sequence-based Transformers and Diffusion-based baseliers on long-horizon benchmarks. The results suggest that semantic world modeling is the key to bridging the gap between low-level human mesh recovery and high-level behavioral reasoning.

---

## Key Features

- **Latent world model**
  - Explicit latent state 
  - Learned transition dynamics
  - Multi Step rollout in latent space

- **Graph based pose encoder**
  - Pose Aware GCN over SMPL-X joints
  - Kinematic consistency preserved

- **Physically grounded losses**
  - MPJPE
  - Velocity consistency
  - Bone-length stability
  - Smooth acceleration regularization

---