# Perception Planning Demo for USV / Mobile Robot Navigation

这是一个面向水上无人船 / 移动机器人导航规划岗位的学习型 demo。项目用纯 Python 把感知、建图、定位、规划和动态风险评估的关键链路串起来，重点是让每个模块都能跑、能画图、能解释，而不是追求完整机器人系统。

当前工程不依赖 ROS2，不引入 Open3D、PCL、scikit-learn 或 scipy；核心依赖只有 `numpy` 和 `matplotlib`。

## 项目目标

这个项目希望回答一个工程问题：机器人如何从传感器数据一步步得到可用于规划的地图、风险场、路径，以及定位误差又会如何反过来影响建图和规划。

总体技术链路如下：

```text
Sensor simulation
-> LiDAR scan / GNSS / IMU
-> occupancy mapping
-> costmap
-> A* / cost-aware planning
-> dynamic obstacle risk
-> localization fusion
-> pose error impact on mapping
```

## 阶段总览

| Stage | 主题 | 输入 | 输出 | 学到什么 | 运行脚本 | 输出图片 / 文件 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 静态障碍物栅格地图 + A* | 几何障碍物、start、goal | occupancy grid、inflated grid、A* path | 障碍物如何变成规划栅格 | `python3 run_demo.py` | `outputs/stage1_astar_grid_map.png` |
| 2 | 2D LiDAR 扫描模拟 | 连续世界、LiDAR pose | LaserScan、hit points、感知栅格 | LaserScan 原始数据如何转成障碍物点 | `python3 run_stage2_lidar_demo.py` | `outputs/stage2_lidar_to_astar.png` |
| 3 | LiDAR hit points 聚类 | hit points | obstacle list、bbox、center | 从点级感知走向对象级表示 | `python3 run_stage3_clustering_demo.py` | `outputs/stage3_lidar_clustering.png` |
| 4 | ray tracing 三态地图 | LaserScan rays | unknown/free/occupied grid | 为什么需要区分 unknown 和 free | `python3 run_stage4_ray_tracing_demo.py` | `outputs/stage4_ray_tracing_unknown_grid.png` |
| 5 | 多帧 LiDAR 融合建图 | 多个 robot poses 的 scan | global trinary map、A* path | 多帧融合如何减少 unknown | `python3 run_stage5_multiframe_mapping_demo.py` | `outputs/stage5_multiframe_mapping.png` |
| 6 | distance field / costmap | obstacle grid | distance field、costmap、cost-aware path | costmap 如何让路径远离障碍物 | `python3 run_stage6_costmap_demo.py` | `outputs/stage6_costmap_planning.png` |
| 6.5 | cost_weight 参数扫描 | 多组 cost_weight | 路径指标 CSV、曲线图 | 安全性和路径长度如何权衡 | `python3 run_stage6_weight_sweep_demo.py` | `outputs/stage6_weight_sweep_metrics.csv`, `outputs/stage6_weight_sweep_paths.png`, `outputs/stage6_weight_sweep_metrics.png` |
| 7A | CPA/TCPA 动态风险 | 动态障碍物状态 | CPA/TCPA、risk level | 如何判断未来最近会遇风险 | `python3 run_stage7a_dynamic_cpa_demo.py` | `outputs/stage7a_dynamic_cpa.png` |
| 7B | 动态风险场 + 规划 | 动态障碍物预测轨迹 | combined costmap、动态风险路径 | 动态目标如何影响路径选择 | `python3 run_stage7b_dynamic_risk_planning_demo.py` | `outputs/stage7b_dynamic_risk_planning.png` |
| 7C | 时间参数化动态安全评估 | 带时间戳的 ego path | clearance over time、动态安全指标 | 空间风险和时间风险的区别 | `python3 run_stage7c_time_aware_eval_demo.py` | `outputs/stage7c_time_aware_metrics.csv`, `outputs/stage7c_time_aware_eval.png` |
| 8A | GNSS/IMU 仿真 + dead reckoning | true trajectory | GNSS、IMU、DR trajectory | 为什么纯 IMU 积分会漂移 | `python3 run_stage8a_localization_sensor_demo.py` | `outputs/stage8a_localization_sensor_demo.png` |
| 8B | GNSS + IMU EKF | GNSS、IMU | fused trajectory、EKF error | 高频预测 + 低频校正的定位融合思想 | `python3 run_stage8b_ekf_localization_demo.py` | `outputs/stage8b_ekf_localization_demo.png` |
| 8C | EKF Q/R 参数扫描 | 同一组 GNSS/IMU、多组 Q/R | tuning CSV、heatmap | Q/R 如何影响误差和平滑性 | `python3 run_stage8c_ekf_tuning_demo.py` | `outputs/stage8c_ekf_tuning_metrics.csv`, `outputs/stage8c_ekf_tuning_heatmap.png`, `outputs/stage8c_best_ekf_trajectory.png` |
| 8D | bias-aware EKF | 带 bias 的 IMU、GNSS | position/velocity/bias estimate | 为什么要估计 IMU bias | `python3 run_stage8d_ekf_bias_demo.py` | `outputs/stage8d_ekf_bias_demo.png` |
| 9 | 定位误差影响建图和规划 | true scan、不同 pose source | map quality metrics、A* paths | 定位误差如何导致地图错位并影响规划 | `python3 run_stage9_pose_error_mapping_demo.py` | `outputs/stage9_pose_error_maps.png`, `outputs/stage9_pose_error_planning.png` |
| 11A | Synthetic 3D PointCloud 数据源 | 合成 3D 场景配置 | points/labels npz、3D scatter、BEV 投影 | 3D 点云如何作为后续 ROI、分割、聚类和建图的输入 | `python3 scripts/stage11a_synthetic_pointcloud_demo.py` | `outputs/stage11a_synthetic_pointcloud.npz`, `outputs/stage11a_synthetic_pointcloud_3d.png`, `outputs/stage11a_synthetic_pointcloud_bev.png` |
| 11B | 3D 点云预处理 + 聚类 + bbox | Stage 11A points/labels | ROI 点云、下采样点云、obstacle clusters、3D bbox CSV | 原始点云如何变成规划器可消费的障碍物对象 | `python3 scripts/stage11b_pointcloud_processing_demo.py` | `outputs/stage11b_pointcloud_processing.png`, `outputs/stage11b_clusters_bbox.png`, `outputs/stage11b_object_list.csv` |
| 11C | 3D bbox 投影到 planning grid + A* | Stage 11B object list | 2D occupancy grid、inflated grid、costmap、A* metrics | 3D 障碍物对象如何变成可规划地图和路径 | `python3 scripts/stage11c_pointcloud_to_planning_demo.py` | `outputs/stage11c_pointcloud_to_planning_map.png`, `outputs/stage11c_planning_metrics.csv` |
| 11D | 点云到规划链路参数敏感性 | Stage 11A 点云、Stage 11B object list | 参数扫描 CSV、规划/感知 sweep 图 | voxel、cluster tolerance、inflation、cost_weight 如何影响结果 | `python3 scripts/stage11d_parameter_sweep_demo.py` | `outputs/stage11d_parameter_sweep_metrics.csv`, `outputs/stage11d_inflation_costweight_sweep.png`, `outputs/stage11d_perception_param_sweep.png` |

## 推荐运行顺序

如果想从感知到规划逐步理解：

```zsh
python3 run_demo.py
python3 run_stage2_lidar_demo.py
python3 run_stage3_clustering_demo.py
python3 run_stage4_ray_tracing_demo.py
python3 run_stage5_multiframe_mapping_demo.py
python3 run_stage6_costmap_demo.py
```

如果重点看动态障碍物：

```zsh
python3 run_stage7a_dynamic_cpa_demo.py
python3 run_stage7b_dynamic_risk_planning_demo.py
python3 run_stage7c_time_aware_eval_demo.py
```

如果重点看定位融合：

```zsh
python3 run_stage8a_localization_sensor_demo.py
python3 run_stage8b_ekf_localization_demo.py
python3 run_stage8c_ekf_tuning_demo.py
python3 run_stage8d_ekf_bias_demo.py
```

如果想看系统联动：

```zsh
python3 run_stage9_pose_error_mapping_demo.py
```

如果想看 3D 点云数据源：

```zsh
python3 scripts/stage11a_synthetic_pointcloud_demo.py
python3 scripts/stage11b_pointcloud_processing_demo.py
python3 scripts/stage11c_pointcloud_to_planning_demo.py
python3 scripts/stage11d_parameter_sweep_demo.py
```

也可以运行一个最小代表流程：

```zsh
python3 run_all_minimal.py
```

## 环境和运行方法

在工程目录下执行：

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

几个最推荐展示的脚本：

```zsh
python3 run_demo.py
python3 run_stage5_multiframe_mapping_demo.py
python3 run_stage7b_dynamic_risk_planning_demo.py
python3 run_stage8d_ekf_bias_demo.py
python3 run_stage9_pose_error_mapping_demo.py
python3 scripts/stage11a_synthetic_pointcloud_demo.py
python3 scripts/stage11b_pointcloud_processing_demo.py
python3 scripts/stage11c_pointcloud_to_planning_demo.py
python3 scripts/stage11d_parameter_sweep_demo.py
```

运行后图片和 CSV 会写入 `outputs/`。这些输出文件是可再生成产物，默认被 `.gitignore` 忽略。

## 代表性结果总结

- 多帧 LiDAR 建图会逐步减少 unknown 区域，让全局 trinary map 更完整。
- distance field / costmap 会让路径不只追求最短，还会倾向远离障碍物。
- cost_weight 扫描可以量化路径长度和安全距离之间的权衡。
- CPA/TCPA 可以用相对运动判断动态障碍物未来是否接近。
- 动态风险场会让规划器避开动态目标的预测轨迹。
- GNSS 低频但提供绝对位置，IMU 高频但积分会漂移。
- EKF 通过 IMU 高频预测和 GNSS 低频校正抑制 dead reckoning 漂移。
- bias-aware EKF 能估计 IMU 加速度 bias，并用 `imu_acc - estimated_bias` 改善长期预测。
- 定位误差会让多帧 LiDAR 投影错位，使障碍物变厚、偏移或重影，进而影响 A* 规划。
- Stage 11A 新增了合成 3D PointCloud 数据源，把水面/地面、箱体、圆柱、岸边/墙体、噪声和离群点统一保存为 `points(N, 3)` 与 `labels(N,)`，用于后续学习“3D 点云如何变成规划可用地图”。
- Stage 11B 在 Stage 11A 点云上加入 ROI 裁剪、voxel 下采样、高度阈值水面/地面分割、欧式聚类和 3D bbox 提取，把点级数据转换成 obstacle list。
- Stage 11C 把 3D bbox 的 x-y footprint 投影成 2D occupancy grid，经过 obstacle inflation 和 distance-based costmap 后接入 normal A* 与 cost-aware A*。由于默认 goal 靠近 wall_or_bank，脚本会检查 start/goal 是否落在 occupied 或 inflated grid，并在需要时切换到 fallback goal。
- Stage 11D 扫描 voxel_size、cluster_tolerance、inflation_radius 和 cost_weight，让“点云处理参数”和“规划安全参数”对路径长度、安全距离、风险代价、聚类数量的影响可解释。

## 当前局限

- 当前主链路仍以 2D 仿真为主，Stage 11A 只是合成 3D PointCloud 数据源，不是真实传感器数据。
- 没有 ROS2 topic、node、launch、tf tree。
- 没有真实 `LaserScan` / `PointCloud2` 消息接口。
- Stage 11B 的高度阈值分割是教学近似，不是 RANSAC 平面分割；欧式聚类和 bbox 也还没有接入 A* 或 2D costmap 投影。
- Stage 11C 是静态 bbox footprint 规划，没有真实 PointCloud2、多帧点云融合、动态障碍物 tracking 或严格时空规划。
- Stage 11D 是小规模离线参数扫描，不是自动调参系统，也没有真实数据集上的统计验证。
- 没有真实 GNSS 经纬度到 ENU / map 的转换。
- 定位模块没有完整 yaw、姿态四元数、gyro bias 或重力补偿。
- LiDAR 建图没有 scan matching、pose graph、loop closure 或概率 log-odds 更新。
- 动态避碰不是严格时空优化，也没有速度规划和闭环重规划。
- 没有 COLREGs 规则。
- 当前不是完整 Nav2 / SLAM / robot_localization 系统。

## 后续扩展方向

- 将各模块 ROS2 节点化，并定义标准 topic / frame。
- 对接 Nav2 costmap 的 layered costmap 思想。
- 从 2D LaserScan 扩展到 3D 点云处理。
- 使用真实 rosbag 数据回放 LiDAR、GNSS、IMU。
- 加入 COLREGs 航行规则和更真实的无人船动力学。
- 实现更完整的 EKF / UKF / 因子图定位。
- 加入 scan matching、pose graph 和回环检测，向完整 SLAM 过渡。

## 文档

- [docs/learning_summary.md](docs/learning_summary.md)：项目知识点总结
- [docs/interview_qa.md](docs/interview_qa.md)：面试问答整理
- [docs/ros2_migration_plan.md](docs/ros2_migration_plan.md)：ROS2 迁移设计草案
