# ROS2 Migration Plan

这份文档是后续把当前纯 Python demo 迁移到 ROS2 的设计草案。目标不是立刻实现，而是明确节点、topic、frame、参数和迁移顺序。

## 1. 为什么要迁移 ROS2

当前工程适合学习算法链路，但真实机器人系统需要模块化、异步通信、时间戳、坐标系管理和可视化工具。ROS2 可以提供：

- 标准消息接口，如 `LaserScan`、`Imu`、`Odometry`、`OccupancyGrid`
- topic 解耦感知、定位、建图和规划模块
- tf2 管理 `map`、`odom`、`base_link`、`lidar_link`
- rosbag 回放真实数据
- RViz 可视化地图、路径、风险场和定位结果
- 后续接入 Nav2、robot_localization 等成熟组件

## 2. 未来节点划分

建议先保持节点职责清晰，不要一开始就做大而全节点。

### lidar_sim_node

负责发布模拟 2D LiDAR：

- 输入：仿真世界、机器人 pose
- 输出：`/scan`
- 对应当前：`src/lidar_sim.py`

### occupancy_mapping_node

负责把 scan 转成 trinary map 或 occupancy map：

- 输入：`/scan`、tf
- 输出：`/map`
- 对应当前：Stage 4 / Stage 5 的 ray tracing 和 multi-frame merge

### costmap_node

负责从 obstacle grid 生成 distance field 和 costmap：

- 输入：`/map`
- 输出：`/local_costmap` 或 `/global_costmap`
- 对应当前：Stage 6

### planner_node

负责运行 A* 或 cost-aware A*：

- 输入：`/map`、`/local_costmap`、start、goal
- 输出：`/global_path`
- 对应当前：`src/astar.py`

### dynamic_obstacle_node

负责动态障碍物状态、CPA/TCPA 和 risk field：

- 输入：动态目标检测或模拟状态
- 输出：`/dynamic_obstacles`、`/risk_field`
- 对应当前：Stage 7A / 7B / 7C

### localization_ekf_node

负责 GNSS + IMU 融合定位：

- 输入：`/imu`、`/gnss/fix` 或 `/gnss/pose`
- 输出：`/odom`、`map -> odom` 或 `odom -> base_link`
- 对应当前：Stage 8B / 8D

### visualization_node

负责整理 debug marker 和可视化辅助信息：

- 输入：地图、路径、风险、定位状态
- 输出：RViz markers、诊断信息

## 3. Topic 设计

初步 topic 可以这样设计：

| Topic | 类型建议 | 含义 |
| --- | --- | --- |
| `/scan` | `sensor_msgs/msg/LaserScan` | 2D LiDAR 扫描 |
| `/odom` | `nav_msgs/msg/Odometry` | 融合定位输出 |
| `/gnss/fix` | `sensor_msgs/msg/NavSatFix` | 原始 GNSS 经纬度 |
| `/gnss/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | 转换后的局部 GNSS 位姿 |
| `/imu` | `sensor_msgs/msg/Imu` | IMU 加速度和角速度 |
| `/map` | `nav_msgs/msg/OccupancyGrid` | 全局 occupancy / trinary map |
| `/local_costmap` | `nav_msgs/msg/OccupancyGrid` 或自定义 costmap | 局部代价地图 |
| `/global_path` | `nav_msgs/msg/Path` | 全局路径 |
| `/dynamic_obstacles` | 自定义 message 或 marker | 动态障碍物状态 |
| `/risk_field` | `nav_msgs/msg/OccupancyGrid` | 动态风险场 |

## 4. Frame 设计

建议 frame tree：

```text
map
-> odom
-> base_link
-> lidar_link
```

含义：

- `map`：全局参考坐标系，适合全局地图和 GNSS 修正
- `odom`：局部连续坐标系，短时平滑但可能漂移
- `base_link`：机器人本体坐标系
- `lidar_link`：LiDAR 传感器坐标系

当前 demo 简化为 world/map frame 下直接计算，迁移 ROS2 后需要明确每个数据属于哪个 frame，并使用 tf2 做转换。

## 5. 参数设计

建议把当前脚本里的常量改成 ROS2 parameters：

| 参数 | 含义 |
| --- | --- |
| `resolution` | 栅格地图分辨率 |
| `inflation_radius` | 障碍物膨胀半径 |
| `cost_weight` | cost-aware A* 风险权重 |
| `lidar_range` | LiDAR 最大距离 |
| `lidar_angle_increment` | LiDAR 角度分辨率 |
| `gnss_noise` | GNSS 观测噪声 |
| `process_noise` | EKF 过程噪声 |
| `bias_process_noise` | IMU bias 随机游走噪声 |
| `treat_unknown_as_obstacle` | unknown 区域规划策略 |

## 6. 与 Nav2 / robot_localization 的对应关系

当前 demo 和 ROS2 成熟生态的对应关系大致是：

- Stage 4 / Stage 5 的 trinary map 对应 occupancy mapping / SLAM 的一部分思想
- Stage 6 的 inflation 和 distance cost 对应 Nav2 costmap inflation layer 的简化版
- Stage 6 / 6.5 的 cost-aware A* 对应全局规划器里加入 costmap 代价的思想
- Stage 8B / 8D 的 EKF 对应 `robot_localization` 中融合 IMU、GNSS、odom 的思想
- Stage 9 展示的是 tf / localization 质量对 mapping 和 planning 的影响

当前实现不是 Nav2，也不是 robot_localization，只是把关键概念拆成更容易理解的最小代码。

## 7. 迁移顺序建议

建议按风险从低到高迁移：

1. 先 topic 化定位：把 GNSS / IMU 仿真和 EKF 输出变成 `/imu`、`/gnss/pose`、`/odom`。
2. 再 topic 化 scan / map：发布 `/scan`，订阅 scan 和 tf，输出 `/map`。
3. 再迁移 planner：订阅 `/map` 或 `/local_costmap`，发布 `/global_path`。
4. 再迁移动态障碍物：发布 `/dynamic_obstacles` 和 `/risk_field`。
5. 最后接近 Nav2 costmap 思想：把 static layer、inflation layer、dynamic risk layer 分层实现。

这样做的好处是每一步都有可验证输出，不会一次性把所有问题混在一起。
