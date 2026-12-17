"""Independent raw stereo and LiDAR observations. No annotations are accepted."""
from dataclasses import dataclass
import cv2
import numpy as np
from geometry import Array, Calibration, project, transform


@dataclass
class Observation:
    sensor: str
    category: str
    center: list[float]
    dimensions: list[float]
    yaw: float
    score: float
    quality: float
    bbox: list[float]
    support: int


def stereo(left: Array, right: Array, calibration: Calibration, detector) -> list[Observation]:
    if left.shape!=right.shape:
        raise ValueError("stereo shape mismatch")
    boxes = detector.predict(left)
    matcher=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,
        P1=200,P2=800,disp12MaxDiff=1,uniquenessRatio=8,speckleWindowSize=50,
        speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity=matcher.compute(cv2.cvtColor(left,cv2.COLOR_BGR2GRAY),
                              cv2.cvtColor(right,cv2.COLOR_BGR2GRAY))/16.
    observations=[]
    for x1,y1,x2,y2,score,idx in boxes:
        label=detector.names[int(idx)]
        if score<0.15 or label not in ("car","person"):
            continue
        u,v=(x1+x2)/2,(y1+y2)/2
        dx,dy=(x2-x1)*0.23,(y2-y1)*0.27
        patch=disparity[int(v-dy):int(v+dy),int(u-dx):int(u+dx)]
        valid=patch[patch>3]
        if len(valid)<10:
            continue
        d=np.median(valid)
        center=calibration.triangulate(np.array([u,v]),d)
        car=label=="car"
        dims=[4.1,1.8,1.55] if car else [0.75,0.65,1.75]
        center*=1+(1.25 if car else 0.25)/center[2]
        if not 1<center[2]<80:
            continue
        mad=np.median(np.abs(valid-d))
        quality=score*(len(valid)/patch.size)/(1+mad/d)
        observations.append(Observation("camera","Car" if car else "Pedestrian",center.tolist(),
            dims,-np.pi/2,score,float(quality),[x1,y1,x2,y2],len(valid)))
    return observations


def clusters(scan: Array) -> list[Array]:
    """Ground separation followed by connectivity in a 20 cm occupancy raster."""
    if scan.ndim!=2 or scan.shape[1]!=4 or not np.isfinite(scan).all():
        raise ValueError("expected finite N x 4 Velodyne returns")
    x,y,z=scan[:,:3].T
    points=scan[(x>1)&(x<80)&(np.abs(y)<40)&(z>-3.5)&(z<2.2),:3]
    if len(points)<8:
        return []
    cells=(points[:,0]//4*20+(points[:,1]+40)//4).astype(int)
    floor=np.full(400,np.inf)
    np.minimum.at(floor,cells,points[:,2])
    ground=points[(points[:,2]<floor[cells]+0.12)&(np.abs(points[:,2]+1.73)<0.6)]
    plane=np.array([0.,0.,-1.73])
    if len(ground)>30:
        design=np.column_stack((ground[:,:2],np.ones(len(ground))))
        fit=np.linalg.lstsq(design,ground[:,2],rcond=None)[0]
        if np.max(np.abs(fit[:2]))<0.12 and abs(fit[2]+1.73)<0.5:
            plane=fit
    heights=points[:,2]-points[:,:2]@plane[:2]-plane[2]
    points=points[(heights>0.24)&(heights<3.2)]
    if not len(points):
        return []
    pixels=np.floor((points[:,:2]+[0,40])*5).astype(int)
    occupied=np.zeros((401,401),np.uint8)
    occupied[tuple(pixels.T)]=1
    _,labels=cv2.connectedComponents(cv2.dilate(occupied,np.ones((3,3),np.uint8)))
    ids=labels[tuple(pixels.T)]
    order=np.argsort(ids)
    groups=np.split(order,np.flatnonzero(np.diff(ids[order]))+1)
    return [points[g] for g in groups if len(g)>=6]


def lidar_candidates(scan: Array, calibration: Calibration) -> list[tuple[Observation,Array]]:
    results=[]
    for group in clusters(scan):
        camera=transform(calibration.camera_from_lidar,group)
        (cx,cz),(a,b),deg=cv2.minAreaRect(camera[:,[0,2]].astype(np.float32))
        length,width=max(a,b),min(a,b)
        height=float(np.ptp(camera[:,1]))
        if height<0.42 or height>2.65 or length>6 or width>2.8 or cz<1:
            continue
        car=length>=1.25
        if not car and (height<0.8 or length<0.15):
            continue
        yaw=-np.deg2rad(deg+(90 if b>a else 0))
        if car and length<2.55 and width<0.85:
            yaw+=np.pi/2
            cz+=1.55
        dims=[max(3.7,length),max(1.65,width),max(1.45,height)] if car else [0.75,0.65,1.75]
        cy=float(camera[:,1].min()+dims[2]/2)
        uv,ok=project(calibration.left,camera)
        if not ok.any():
            continue
        pixels=uv[ok]
        box=np.concatenate([pixels.min(0),pixels.max(0)]).tolist()
        quality=float(np.clip(len(group)/(110 if car else 45),0.04,1))
        results.append((Observation("lidar","Car" if car else "Pedestrian",[cx,cy,cz],
            dims,float(yaw),quality,quality,box,len(group)),group))
    return results


def lidar(scan: Array, calibration: Calibration) -> list[Observation]:
    return [observation for observation, _ in lidar_candidates(scan, calibration)]
