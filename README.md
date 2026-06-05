# Perception Planning Demo

一个用 Python 编写的感知、建图、定位与路径规划学习项目。项目用可视化 demo 串起 2D LiDAR、栅格地图、A*、costmap、动态障碍物风险、GNSS/IMU EKF，以及简化 3D 点云到规划地图的流程。

这个项目不是完整的 ROS2 / Nav2 / SLAM 系统，也不直接对接真实传感器数据。它更适合用来学习机器人导航链路中的核心概念，并作为个人 Python 工程练习项目展示。

## 适合学习的知识点

- Python 项目组织、脚本入口、模块拆分和类型标注
- `numpy` 数组计算与基础数值仿真
- `matplotlib` 可视化和结果图片保存
- 2D LiDAR 扫描模拟、ray tracing 与占据栅格地图
- A* 路径搜索、障碍物膨胀、distance field 与 costmap
- 动态障碍物 CPA/TCPA 风险评估
- GNSS/IMU 轨迹仿真、dead reckoning 与 EKF 融合
- 点云 ROI 裁剪、voxel 下采样、简化聚类、bbox 提取和投影建图
- 参数扫描、CSV 指标输出和结果对比

## 项目功能

项目按 stage 组织，每个 stage 是一个可以独立运行的学习 demo：

| Stage | 功能 | 运行脚本 | 主要输出 |
| --- | --- | --- | --- |
| 1 | 静态障碍物栅格地图与 A* 路径规划 | `python3 run_demo.py` | `outputs/stage1_astar_grid_map.png` |
| 2 | 2D LiDAR 扫描模拟，并转为可规划栅格 | `python3 run_stage2_lidar_demo.py` | `outputs/stage2_lidar_to_astar.png` |
| 3 | LiDAR hit points 欧式聚类与障碍物列表 | `python3 run_stage3_clustering_demo.py` | `outputs/stage3_lidar_clustering.png` |
| 4 | ray tracing 生成 unknown/free/occupied 三态地图 | `python3 run_stage4_ray_tracing_demo.py` | `outputs/stage4_ray_tracing_unknown_grid.png` |
| 5 | 多帧 LiDAR 融合建图与路径规划 | `python3 run_stage5_multiframe_mapping_demo.py` | `outputs/stage5_multiframe_mapping.png` |
| 6 | distance field、costmap 与 cost-aware A* | `python3 run_stage6_costmap_demo.py` | `outputs/stage6_costmap_planning.png` |
| 6.5 | `cost_weight` 参数扫描 | `python3 run_stage6_weight_sweep_demo.py` | CSV 与路径/指标图 |
| 7A | 动态障碍物 CPA/TCPA 风险判断 | `python3 run_stage7a_dynamic_cpa_demo.py` | `outputs/stage7a_dynamic_cpa.png` |
| 7B | 动态风险场叠加到规划 costmap | `python3 run_stage7b_dynamic_risk_planning_demo.py` | `outputs/stage7b_dynamic_risk_planning.png` |
| 7C | 带时间维度的动态安全评估 | `python3 run_stage7c_time_aware_eval_demo.py` | CSV 与评估图 |
| 8A | GNSS/IMU 仿真与 dead reckoning | `python3 run_stage8a_localization_sensor_demo.py` | `outputs/stage8a_localization_sensor_demo.png` |
| 8B | GNSS + IMU EKF 定位融合 | `python3 run_stage8b_ekf_localization_demo.py` | `outputs/stage8b_ekf_localization_demo.png` |
| 8C | EKF Q/R 参数扫描 | `python3 run_stage8c_ekf_tuning_demo.py` | CSV、heatmap 与轨迹图 |
| 8D | bias-aware EKF 估计 IMU bias | `python3 run_stage8d_ekf_bias_demo.py` | `outputs/stage8d_ekf_bias_demo.png` |
| 9 | 定位误差对建图与规划的影响 | `python3 run_stage9_pose_error_mapping_demo.py` | map/planning 对比图 |
| 11A | 合成 3D PointCloud 数据源 | `python3 scripts/stage11a_synthetic_pointcloud_demo.py` | NPZ、3D scatter、BEV 图 |
| 11B | 点云预处理、聚类与 3D bbox 提取 | `python3 scripts/stage11b_pointcloud_processing_demo.py` | bbox CSV 与可视化图 |
| 11C | 3D bbox 投影到 2D planning grid 并规划 | `python3 scripts/stage11c_pointcloud_to_planning_demo.py` | planning map 与指标 CSV |
| 11D | 点云到规划链路参数敏感性扫描 | `python3 scripts/stage11d_parameter_sweep_demo.py` | 参数扫描 CSV 与图 |

运行结果会写入 `outputs/`。该目录是可再生成产物，默认不提交到 Git。

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── run_all_minimal.py
├── run_demo.py
├── run_stage*.py
├── scripts/
│   ├── stage11a_synthetic_pointcloud_demo.py
│   ├── stage11b_pointcloud_processing_demo.py
│   ├── stage11c_pointcloud_to_planning_demo.py
│   └── stage11d_parameter_sweep_demo.py
├── src/
│   ├── astar.py
│   ├── grid_map.py
│   ├── lidar_sim.py
│   ├── dynamic_obstacles.py
│   ├── localization_*.py
│   ├── pointcloud_*.py
│   ├── visualize.py
│   └── world.py
└── docs/
    ├── learning_summary.md
    ├── interview_qa.md
    └── ros2_migration_plan.md
```

## 环境要求

- Python 3.10 或更高版本
- 依赖：`numpy`、`matplotlib`
- 当前项目不依赖 ROS2、Open3D、PCL、scikit-learn 或 scipy

## 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果你已经有可用的 Python 环境，也可以只执行：

```bash
pip install -r requirements.txt
```

## 运行方法

推荐先运行最小展示流程：

```bash
python3 run_all_minimal.py
```

也可以单独运行某个 stage，例如：

```bash
python3 run_demo.py
python3 run_stage5_multiframe_mapping_demo.py
python3 run_stage7b_dynamic_risk_planning_demo.py
python3 run_stage8d_ekf_bias_demo.py
```

3D 点云相关 stage 需要按顺序运行，因为后一个脚本会读取前一个脚本生成的数据：

```bash
python3 scripts/stage11a_synthetic_pointcloud_demo.py
python3 scripts/stage11b_pointcloud_processing_demo.py
python3 scripts/stage11c_pointcloud_to_planning_demo.py
python3 scripts/stage11d_parameter_sweep_demo.py
```

## 示例运行结果

运行 `python3 run_demo.py` 后，终端会输出类似：

```text
world size: 20.0m x 20.0m
resolution: 0.20 m/grid
grid shape: (100, 100)
whether path found: yes
path length (m): 26.50
output image path: .../outputs/stage1_astar_grid_map.png
```

运行 `python3 run_all_minimal.py` 会依次执行几个代表性 demo，并在每个 stage 完成后打印 `OK` 和输出文件路径。

## 常见问题

**1. 为什么运行后没有看到 `outputs/` 目录？**

脚本运行时会自动创建 `outputs/`。如果脚本中途报错，请先确认依赖是否安装成功。

**2. 为什么 Stage 11B/11C/11D 报缺少输入文件？**

点云相关 stage 有依赖顺序。请先运行 Stage 11A 生成 `outputs/stage11a_synthetic_pointcloud.npz`，再运行 Stage 11B；Stage 11C/11D 还需要 Stage 11B 生成的 bbox CSV。

**3. `python` 命令不可用怎么办？**

在部分 Linux 环境里命令名是 `python3`。本项目 README 使用 `python3` 作为默认命令。

**4. 这个项目可以直接用于真实机器人吗？**

不建议。当前实现用于学习和可视化解释，没有真实传感器接口、闭环控制、实时系统处理和安全验证。

## 当前局限

- 主要是离线仿真和教学 demo，不是完整机器人系统。
- 没有 ROS2 node、topic、launch、tf tree 或真实 rosbag 回放。
- 点云处理是简化实现，没有使用真实 `PointCloud2`、RANSAC 地面分割或多帧点云融合。
- 定位模块没有完整姿态、四元数、gyro bias、重力补偿或地理坐标到 ENU 转换。
- 动态避障不是严格时空优化，也没有速度规划、闭环重规划或 COLREGs 规则。

## 后续可改进方向

- 将核心模块封装成 ROS2 node，并补充标准 topic/frame 设计。
- 接入真实 `LaserScan`、`PointCloud2`、GNSS 和 IMU 数据。
- 增加概率 log-odds mapping、scan matching、pose graph 和 loop closure。
- 将 costmap 设计扩展为 layered costmap。
- 引入更完整的 EKF/UKF 或因子图定位。
- 加入动态障碍物 tracking、速度规划和闭环重规划。
- 补充单元测试和更稳定的命令行参数配置。

## 文档

- [docs/learning_summary.md](docs/learning_summary.md)：项目知识点总结
- [docs/interview_qa.md](docs/interview_qa.md)：面试问答整理
- [docs/ros2_migration_plan.md](docs/ros2_migration_plan.md)：ROS2 迁移设计草案
