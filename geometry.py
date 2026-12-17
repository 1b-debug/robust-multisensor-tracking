"""KITTI rectified projection, stereo and causal pose transforms in SI units."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def homogeneous(matrix: Array) -> Array:
    out = np.eye(4)
    out[:3, :matrix.shape[1]] = matrix
    return out


def transform(matrix: Array, points: Array) -> Array:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def project(projection: Array, points: Array) -> tuple[Array, Array]:
    pixels = transform(projection, np.asarray(points, dtype=float))
    valid = np.isfinite(pixels).all(axis=-1) & (pixels[..., 2] > 1e-5)
    uv = np.full_like(pixels[..., :2], np.nan)
    np.divide(pixels[..., :2], pixels[..., 2:3], where=valid[..., None], out=uv)
    return uv, valid


def angle(value: float) -> float:
    return float(np.arctan2(np.sin(value),np.cos(value)))


@dataclass(frozen=True)
class Calibration:
    left: Array
    right: Array
    camera_from_lidar: Array
    lidar_from_imu: Array
    digest: str

    @classmethod
    def read(cls, path: Path) -> "Calibration":
        raw = path.read_bytes()
        fields = {}
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            key, *numbers = line.split()
            values = np.array(numbers, dtype=float).reshape(3,-1)
            if not np.isfinite(values).all():
                raise ValueError("non-finite calibration")
            fields[key.rstrip(":")] = values
        required={"P2","P3","Tr_velo_cam","Tr_imu_velo","R_rect"}
        if missing:=required-fields.keys():
            raise ValueError(f"missing calibration: {sorted(missing)}")
        for key in required:
            if fields[key].shape!=(3,3 if key=="R_rect" else 4):
                raise ValueError(f"invalid {key}")
        for key in ("R_rect","Tr_velo_cam","Tr_imu_velo"):
            rot=fields[key][:,:3]
            if not np.allclose(rot.T@rot,np.eye(3),atol=1e-5) or np.linalg.det(rot)<0:
                raise ValueError("invalid extrinsic rotation")
        return cls(fields["P2"], fields["P3"],
                   homogeneous(fields["R_rect"]) @ homogeneous(fields["Tr_velo_cam"]),
                   homogeneous(fields["Tr_imu_velo"]),hashlib.sha256(raw).hexdigest())

    def triangulate(self, uv: Array, disparity: float) -> Array:
        if disparity<=0 or not np.isfinite([*uv,disparity]).all():
            raise ValueError("stereo needs finite pixels and positive disparity")
        u,v=uv
        equations = np.stack([self.left[0]-u*self.left[2],self.left[1]-v*self.left[2],
                              self.right[0]-(u-disparity)*self.right[2]])
        point=np.linalg.solve(equations[:,:3],-equations[:,3])
        if point[2]<=1e-5:
            raise ValueError("point behind camera")
        return point

    def world_from_camera(self, pose: Array) -> Array:
        return pose @ np.linalg.inv(self.camera_from_lidar @ self.lidar_from_imu)


def ego_pose(row: Array, origin: Array) -> Array:
    """Local ENU approximation with OXTS roll, pitch and yaw in radians."""
    lat,lon,h,roll,pitch,yaw=row[:6]
    if not np.isfinite(row[:6]).all():
        raise ValueError("non-finite pose")
    east,north=np.deg2rad([lon-origin[1],lat-origin[0]])*6378137
    east*=np.cos(np.deg2rad(origin[0]))
    cr,cp,cy=np.cos([roll,pitch,yaw])
    sr,sp,sy=np.sin([roll,pitch,yaw])
    pose=np.eye(4)
    pose[:3,:3]=[[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                  [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]]
    pose[:3,3]=[east,north,h-origin[2]]
    return pose
