# Coordinate and timing contract v1

All frames are right-handed. Points are column vectors, distances metres, angles radians, times seconds.

```
world (local East, North, Up at first GPS sample)
  ↑ T_world_from_imu(t)  yaw about +Up, CCW East → North, Rz Ry Rx
IMU (x forward, y left, z up)
  ↓ Tr_imu_velo
Velodyne (x forward, y left, z up, origin at scanner)
  ↓ R_rect · Tr_velo_cam
rectified camera 0 (x right, y down, z forward)
  ↓ P2 or P3 then divide by depth
left or right colour image (u right, v down)
```

T_C_from_A = T_C_from_B T_B_from_A. Transform velocities by rotation only. World is a local tangent approximation at the first fix. GPS provides recorded ego motion and never object identity. KITTI labels give bottom centre, h,w,l and rotation about camera +y. Convert bottom to geometric centre by subtracting h/2 in camera y. The length axis is (cos ry,0,−sin ry). Internal boxes use geometric centre, length, width, height, yaw. Stereo triangulation uses both rectified projection matrices. Behind-camera and near-zero depths are invalid.

Tracking provides frame indices. Use nominal 10 Hz (t = frame/10), with no claim of measured acquisition jitter or subframe synchronization. Events are ordered by receipt. A prediction never sees observations acquired or received after its cut-off. Keep acquisition, receipt, processing and command application distinct. No interpolation through missing LiDAR. Sequence 0001 lacks scans 177–180 in the published ZIP.

# Split rationale

Before model development, the only inputs to grouping were the training archive index, official sequence boundaries, GPS trajectories and annotation counts. Adjacent stretches 01–07, 08–09, 11–12 and the city-centre cluster 00/14–17 stay together. 18–19 are conservatively paired. Group numbers are geographic blocks, not verified raw drive identifiers. The estimand concerns held-out sequences. Sequence 17 has no valid Car. Keep its false positives for pooled metrics. The training split has relatively few pedestrians, so report that class separately. No official test footage, Raw, or KITTI-pretrained detectors. Recheck hashes after full transfer.

Data © KITTI authors, [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/). [Tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php). Cite Geiger, Lenz and Urtasun (CVPR 2012) and Geiger et al. (IJRR 2013).
