# Learning Summary

这份文档用学习笔记的方式总结本项目的核心知识点。它不是完整机器人教材，更像是一条从“传感器数据”走到“可解释规划结果”的路线图。

## 1. 感知到规划的核心链路

机器人规划器通常不能直接使用原始传感器数据。原始 LiDAR、GNSS、IMU 要先经过坐标转换、地图构建、风险建模和定位融合，最后才变成规划器能消费的栅格地图、costmap 或路径约束。

本项目的主线是：

```text
sensor simulation
-> perception / mapping
-> occupancy grid / trinary grid
-> costmap / risk field
-> A* / cost-aware A*
-> dynamic obstacle risk
-> localization fusion
-> pose error impact on mapping
```

真正重要的不是某个单独算法，而是理解数据在模块之间如何流动。

## 2. LiDAR LaserScan 如何变成地图

2D LiDAR 的原始数据可以理解为一组 angle-range。每个 range 只说明某个方向上距离最近障碍物有多远。

要把它变成地图，通常需要几步：

- 根据机器人 pose 把极坐标 range 转成世界坐标点。
- 用 hit points 标记 occupied cell。
- 用 ray tracing 标记射线经过的 free cell。
- 没有被射线覆盖的地方保持 unknown。
- 多帧扫描通过 robot pose 融合成更完整的 global map。

这正是 Stage 2 到 Stage 5 在做的事情。

## 3. Occupancy Grid / Trinary Grid / Costmap 的区别

occupancy grid 通常是二值的：0 表示可通行，1 表示障碍物。它适合直接给 A* 使用，但表达能力有限。

trinary grid 有三种状态：

- unknown：没有观测到
- free：射线经过，认为可通行
- occupied：射线终点命中障碍物

这个区别很重要，因为 unknown 不应该总是被当成 free。保守系统可能把 unknown 当障碍，探索系统可能允许进入 unknown。

costmap 不是只表达能不能走，而是表达走某个地方的代价。离障碍物越近，代价越高。这样规划器可以在可通行的基础上更偏向安全路径。

## 4. A* 和 Cost-Aware A* 的区别

普通 A* 主要优化几何路径长度，只要不碰到障碍物，它通常会走最短路线。

cost-aware A* 在运动代价之外加入 costmap 代价：

```text
total_cost = motion_cost + cost_weight * risk_cost
```

`cost_weight` 越大，路径越倾向远离障碍物，但也可能更长。Stage 6.5 的参数扫描展示了这种“路径长度 vs 安全距离”的权衡。

## 5. 动态障碍物 CPA/TCPA 是什么

CPA 是 closest point of approach，表示未来最近会遇距离。TCPA 是 time to CPA，表示多久之后达到最近会遇点。

在无人船场景里，其他船舶不是静态障碍物。只看当前距离可能不够，因为两个目标可能正在快速接近。CPA/TCPA 用相对位置和相对速度判断未来风险，是动态避碰的基础指标。

Stage 7A 先计算风险，Stage 7B 把动态目标预测轨迹投影成 risk field，Stage 7C 再加入时间参数化评估 ego path 和动态目标是否会在同一时间接近。

## 6. GNSS/IMU/EKF 定位融合的工程含义

GNSS 提供绝对位置，长期稳定，但频率低、噪声大。IMU 频率高，可以提供连续运动信息，但加速度噪声和 bias 积分后会导致速度、位置漂移。

EKF 的核心作用是把两者放进一个 prediction-update 框架：

- prediction：用 IMU 高频预测位置和速度
- update：用 GNSS 低频位置观测校正状态

Stage 8B 使用 `[px, py, vx, vy]` 状态展示最小 GNSS/IMU EKF。Stage 8C 扫描 Q/R 参数，说明过程噪声和观测噪声如何影响误差和平滑性。Stage 8D 把加速度 bias 纳入状态，进一步展示 bias estimation 的意义。

## 7. 定位误差为什么会影响建图和规划

LiDAR scan 本身是在 sensor/base_link 坐标系下的测量。要融合到 global map，必须依赖 robot pose 或 tf。

如果 pose 错了，同一帧 scan 会被投影到错误位置。多帧融合时，这种错误会造成：

- 障碍物变厚
- 障碍物偏移
- 同一个障碍物出现重影
- free space 被错误标记
- planning grid 和 costmap 变差

Stage 9 用同一组真实 LiDAR scan，对比 true pose、GNSS pose、dead reckoning pose、EKF pose 和 bias-aware EKF pose 的建图质量，展示定位质量如何影响后续规划输入。

## 8. Synthetic 3D PointCloud 数据源解决什么问题

Stage 11A 开始把项目从 2D LaserScan 教学链路扩展到 3D 点云教学链路。它先不做聚类、不做 A*，只提供一个可复现的合成点云数据源：

```text
points: shape (N, 3), columns are x/y/z
labels: shape (N,), teaching labels for visualization
```

合成场景包含水面/地面、箱体障碍物、圆柱/浮标、岸边/墙体、随机噪声和离群点。障碍物只采样可见表面点，并加入轻微 z 噪声和远处点稀疏化，用来模拟一点真实点云的外观特征。

合成点云和真实点云的关系是：数据结构和后续处理入口相似，但复杂度低很多。真实 3D LiDAR 还会遇到传感器扫描线结构、运动畸变、遮挡、多回波、反射强度、标定误差和 ROS2 `PointCloud2` 字段解析等问题。Stage 11A 暂时不处理这些，只让后续 ROI、下采样、分割、聚类和 2D costmap 投影有一个轻量输入。

运行方式：

```zsh
python3 scripts/stage11a_synthetic_pointcloud_demo.py
```

输出文件：

- `outputs/stage11a_synthetic_pointcloud.npz`
- `outputs/stage11a_synthetic_pointcloud_3d.png`
- `outputs/stage11a_synthetic_pointcloud_bev.png`

当前局限：它不是 Open3D 可视化，也不是 PCL/ROS2 点云管线；不解析真实 `PointCloud2`，不做 ROI、voxel downsample、地面/水面分割、欧式聚类或规划地图生成。

## 9. 3D 点云如何变成障碍物对象

Stage 11B 把 Stage 11A 的 raw points 处理成结构化 obstacle list。这个阶段仍不做 A*，重点是点云预处理到 bbox 的中间表示：

```text
raw points
-> ROI crop
-> voxel downsample
-> water/ground segmentation
-> obstacle candidate points
-> Euclidean clusters
-> 3D bounding boxes
```

ROI 裁剪解决的是“只处理感兴趣空间”的问题。真实系统通常不会把车后、船后、过远、过高或明显无关的点全部送进后续模块，否则计算量会变大，也更容易引入噪声。

体素下采样把空间划成固定大小的 voxel，同一个 voxel 里只保留一个代表点。这样可以减少点数、降低聚类计算量，同时尽量保留障碍物的大致形状。Stage 11B 用 numpy 对每个 voxel 取均值，不依赖 Open3D。

水面/地面分割目前使用高度阈值：

```text
abs(z - water_z) <= z_threshold -> water_or_ground
z > water_z + z_threshold -> obstacle candidate
```

这是教学版工程近似。它适合当前水平场景，但真实 3D LiDAR 会遇到坡面、船体姿态变化、波浪、传感器安装角误差和非平整地面，后续可以替换成 RANSAC 平面分割或更完整的地面滤波。

欧式聚类把距离小于 `cluster_tolerance` 的点看成连通关系，通过 BFS 找出一簇簇障碍物点。太小的簇通常是噪声，太大的簇可能是岸边/墙体或异常连通区域，因此 Stage 11B 用 `min_cluster_size` 和 `max_cluster_size` 做过滤。

3D bbox 是把点云簇转换成规划或跟踪模块更容易消费的对象级表示。一个 bbox 至少包含中心、尺寸、最小角点、最大角点和点数。后续 Stage 11C 可以把这些 bbox 投影到 2D planning grid 或 costmap，再交给 A*。

运行方式：

```zsh
python3 scripts/stage11b_pointcloud_processing_demo.py
```

输出文件：

- `outputs/stage11b_pointcloud_processing.png`
- `outputs/stage11b_clusters_bbox.png`
- `outputs/stage11b_object_list.csv`

## 10. 3D bbox 如何变成 2D planning map

Stage 11C 把 Stage 11B 的 3D bbox/object list 接到已有 A* 链路上。规划器通常不直接消费 3D 点云簇，而是使用更低维、更稳定的地图表示。对地面机器人或水面无人船来说，一个常见近似是把 3D bbox 的 x-y footprint 投影到 2D map：

```text
3D bbox: [min_x, max_x] x [min_y, max_y] x [min_z, max_z]
2D footprint: [min_x, max_x] x [min_y, max_y]
```

occupancy grid 表示“这个 cell 能不能走”：bbox footprint 内的 cell 标记为 occupied。costmap 表示“这个 cell 有多不推荐走”：离障碍物越近 cost 越高，离障碍物足够远 cost 接近 0。前者是硬约束，后者是软代价。

obstacle inflation 的作用是把机器人/无人船自身尺寸和安全距离编码进地图。如果只把 bbox 几何边界设为障碍，A* 可能贴边走；膨胀后，路径会自然远离障碍物边缘。

normal A* 只看 inflated occupancy grid，主要优化几何路径长度。cost-aware A* 在运动代价之外加入 `cost_weight * costmap[cell]`，因此会倾向选择更远离障碍物的路径。它不一定最短，但通常更安全。

start/goal 合法性检查很重要。Stage 11C 的默认 goal `(18.0, 8.0)` 靠近 wall_or_bank，障碍膨胀后可能落入 inflated obstacle 区域。如果 start 或 goal 在 occupied/inflated grid 上，A* 会失败或产生误导性结果。因此脚本会打印 warning，并在默认 goal 无效时自动切换到 fallback goal `(18.0, 7.2)`，同时把 `goal_was_fallback` 写入 metrics CSV。

运行方式：

```zsh
python3 scripts/stage11c_pointcloud_to_planning_demo.py
```

输出文件：

- `outputs/stage11c_pointcloud_to_planning_map.png`
- `outputs/stage11c_planning_metrics.csv`

当前局限：Stage 11C 只做静态 bbox footprint 规划；没有真实 `PointCloud2`，没有多帧点云融合，没有动态障碍物 tracking，也没有严格时空规划或路径跟踪闭环。

## 11. 为什么要做参数敏感性分析

Stage 11D 不新增算法，而是把 Stage 11B/11C 中最关键的参数拿出来做小规模扫描。单次跑通只能说明链路可用；参数敏感性分析可以回答“为什么这个结果可信、改参数会怎样、面试时如何解释取值”。

点云处理参数主要影响 obstacle list：

- `voxel_size` 越大，下采样越强，点数越少，运行更快，但小物体细节更容易丢失。
- `cluster_tolerance` 越小，一个真实障碍物可能被切成多个簇；越大，不同障碍物或墙体更容易被连在一起。

规划参数主要影响路径安全性和可达性：

- `inflation_radius` 越大，障碍物膨胀越多，路径离障碍更远，但狭窄通道可能被堵住，goal 也更容易落入 inflated obstacle。
- `cost_weight` 越大，cost-aware A* 越重视远离障碍，通常路径会略长，但风险代价更低。

Stage 11C 的当前结果已经展示了 normal A* 与 cost-aware A* 的差异：normal A* 路径更短，但更贴近障碍；cost-aware A* 路径略长，却能提高最小障碍距离并降低总风险代价。Stage 11D 把这种结论从单点参数扩展成一组曲线和表格。

运行方式：

```zsh
python3 scripts/stage11d_parameter_sweep_demo.py
```

输出文件：

- `outputs/stage11d_parameter_sweep_metrics.csv`
- `outputs/stage11d_inflation_costweight_sweep.png`
- `outputs/stage11d_perception_param_sweep.png`

当前局限：Stage 11D 是教学版离线扫描，不是贝叶斯优化或自动调参；使用的是合成点云和单帧静态 bbox，没有真实 `PointCloud2`、多帧融合、动态障碍物 tracking 或严格时空规划。

## 12. 这个项目与真实无人船系统的差距

这个项目是教学版最小闭环，和真实系统还有明显差距：

- 当前主链路仍以 2D 仿真为主，Stage 11A 只是合成 3D PointCloud 数据源，不是真实传感器。
- 没有 ROS2 topic、tf、launch 和 lifecycle。
- 没有真实 PointCloud2、NavSatFix、Imu、Odometry 消息。
- 没有真实 PointCloud2 解析；Stage 11B 的点云 ROI、下采样、分割和聚类仍是教学版，不是完整生产管线。
- Stage 11C 已把 bbox 投影到 planning grid / costmap 并接 A*，但仍然是静态单帧教学链路。
- Stage 11D 只做合成场景上的小规模参数扫描，没有真实数据集、统计显著性分析或在线自适应调参。
- 没有真实 GNSS 经纬度到 ENU 的转换。
- 没有完整姿态估计、重力补偿和 gyro bias。
- 没有 scan matching、pose graph 或 loop closure。
- 动态避碰没有 COLREGs，也不是严格时空优化。
- 没有接入 Nav2 或 robot_localization。

但它覆盖了很多导航规划岗位面试里最常被问到的基础链路：感知数据如何变地图，地图如何变 costmap，costmap 如何影响路径，动态风险如何建模，定位融合为什么重要，以及定位误差如何影响建图和规划。
