import open3d as o3d
import numpy as np
import os
from scipy.spatial.transform import Rotation as R

dataset_path = "/home/zcq/dataset/rgbd_dataset_freiburg1_room"
assoc_file = "/home/zcq/code/ORB_SLAM3_detailed_comments/Examples/RGB-D/associations/fr1_room.txt"
traj_file = "/home/zcq/code/ORB_SLAM3_detailed_comments/CameraTrajectory.txt"

# -------- 1. 读取 ORB-SLAM3 TUM 轨迹，按时间戳存 --------
poses = {}
with open(traj_file) as f:
    for line in f:
        if line.startswith("#") or len(line.strip()) == 0:
            continue
        t, tx, ty, tz, qx, qy, qz, qw = map(float, line.split())
        rot = R.from_quat([qx, qy, qz, qw]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = [tx, ty, tz]
        poses[t] = T

# -------- 2. TSDF Volume --------
volume = o3d.pipelines.integration.ScalableTSDFVolume(
    voxel_length=0.01,
    sdf_trunc=0.04,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
)

# -------- 3. 相机内参 --------
intrinsic = o3d.camera.PinholeCameraIntrinsic(
    o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault
)

# -------- 4. 逐帧融合（时间戳对齐） --------
max_dt = 0.02  # 20ms 对齐窗口

for line in open(assoc_file):
    t_rgb, rgb_path, t_depth, depth_path = line.strip().split()
    t_rgb = float(t_rgb)

    # 找最近的 pose
    closest_t = min(poses.keys(), key=lambda t: abs(t - t_rgb))
    if abs(closest_t - t_rgb) > max_dt:
        continue

    color = o3d.io.read_image(os.path.join(dataset_path, rgb_path))
    depth = o3d.io.read_image(os.path.join(dataset_path, depth_path))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color, depth,
        depth_scale=5000.0,
        depth_trunc=3.0,
        convert_rgb_to_intensity=False
    )

    volume.integrate(
        rgbd,
        intrinsic,
        np.linalg.inv(poses[closest_t])
    )

# -------- 5. 导出结果 --------
#从之前构建的 TSDF 体素体积（volume） 中，提取出三角网格模型（Triangle Mesh）
mesh = volume.extract_triangle_mesh()
#为三角网格的每个顶点计算法向量（Normal Vector） —— 法向量是垂直于顶点所在表面的向量，描述了顶点 “朝向哪个方向”。
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh("../reconstruction.ply", mesh)
o3d.visualization.draw_geometries([mesh])
