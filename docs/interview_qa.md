# Interview Q&A

这份文档把项目内容整理成面试问答。回答尽量控制在 30 到 90 秒能讲完，适合口头表达。

## 1. 你理解无人船感知到规划的整体链路吗？

我的理解是，规划器通常不会直接用原始传感器数据，而是先把 LiDAR、GNSS、IMU 等数据转换成更结构化的地图、定位和风险信息。比如 LiDAR scan 经过坐标转换和 ray tracing 变成 occupancy grid 或 trinary grid，再根据障碍物距离生成 costmap。定位模块用 GNSS/IMU 融合得到 robot pose，规划模块再基于地图和 pose 做 A* 或 cost-aware A*。如果有动态障碍物，还要预测它们的运动并构建动态风险。

## 2. LiDAR 原始 LaserScan 如何变成规划用的地图？

LaserScan 本质是一组 angle-range 数据。先根据机器人 pose 把每个 range 转成世界坐标下的 hit point，这些点可以标记 occupied。更进一步，用 ray tracing 把从雷达到 hit point 之间的射线路径标记为 free，没有被观测到的区域保持 unknown。多帧扫描再通过 robot pose 融合，就能得到更完整的 global trinary map，最后转换成规划器能用的 binary obstacle grid。

## 3. Occupancy grid、trinary grid、costmap 有什么区别？

occupancy grid 通常是二值地图，只表示障碍和非障碍。trinary grid 多了 unknown、free、occupied 三种状态，可以区分“确定空闲”和“还没观测过”。costmap 则是在可通行基础上表达风险或代价，比如离障碍物越近代价越高。A* 可以直接用 occupancy grid，cost-aware A* 会结合 costmap 让路径更安全。

## 4. 为什么要做 ray tracing？

如果只记录 LiDAR hit point，我们只能知道障碍物在哪里，但不知道射线经过的空间是空闲的。ray tracing 的意义是把雷达到命中点之间的区域标成 free，把没有被射线覆盖的区域保留为 unknown。这对规划很重要，因为 unknown 和 free 在安全策略上不应该总是一样。

## 5. 为什么单帧 LiDAR 不够，需要多帧融合？

单帧 LiDAR 只能看到当前视角下的一部分环境，遮挡区域和远处区域会保持 unknown。机器人移动后，从不同位置观察同一个环境，可以逐步补全 free 和 occupied 区域。多帧融合能扩大已知地图范围，减少 unknown，让后续路径规划更稳定。不过这依赖准确的 robot pose，否则多帧会错位。

## 6. 为什么 cost-aware A* 会比普通 A* 更安全？

普通 A* 主要优化路径长度，只要不撞障碍物，就可能贴着障碍物边缘走。cost-aware A* 在运动代价之外加入 costmap 代价，离障碍物越近代价越高，所以路径会倾向保持更大的安全距离。代价是路径可能更长，因此需要调 `cost_weight` 在安全和效率之间做权衡。

## 7. 动态障碍物为什么要看 CPA/TCPA？

动态障碍物的风险不只取决于当前距离，还取决于相对速度。CPA 表示未来最近会遇距离，TCPA 表示多久之后到达最近会遇点。如果 TCPA 很小且 CPA 很近，就说明未来可能发生冲突。对于无人船来说，这是判断其他船舶会不会靠近、是否需要提前避让的基础指标。

## 8. 动态风险场和严格时空规划有什么区别？

动态风险场通常是把动态障碍物未来一段时间可能经过的区域投影到二维 costmap 上，规划器会绕开这些高风险区域。它比较直观，也容易接入 A*。严格时空规划会同时考虑位置和时间，在 x-y-t 空间中搜索或优化，能更精确判断“谁在什么时候到达哪里”。本 demo 的动态风险场是教学版近似，不是完整时空规划。

## 9. GNSS 和 IMU 各自有什么优缺点？

GNSS 的优点是提供绝对位置，长期不会像惯性积分那样一直漂，但它频率低、噪声大，也可能受遮挡或多路径影响。IMU 的优点是频率高、短时连续性好，但加速度噪声和 bias 积分到速度、位置后会导致漂移。所以工程里经常把 GNSS 和 IMU 融合，用 IMU 预测，用 GNSS 校正。

## 10. EKF 在 GNSS/IMU 融合中做了什么？

EKF 把定位融合拆成 prediction 和 update。prediction 阶段用 IMU 加速度传播状态，比如位置和速度；update 阶段用 GNSS 位置观测修正预测结果。Q 表示过程模型或 IMU 预测的不确定性，R 表示 GNSS 观测噪声。Q/R 的相对大小决定滤波器更相信 IMU 还是 GNSS。

## 11. 为什么要估计 IMU bias？

IMU bias 不是简单白噪声，它会在积分中持续累积，造成速度和位置长期漂移。普通 4 状态 EKF 可以用 GNSS 把位置拉回来，但它不知道 IMU 到底偏了多少。bias-aware EKF 把加速度 bias 放进状态里估计，预测时用 `imu_acc - estimated_bias` 积分，这样可以从源头减少漂移。

## 12. 定位误差为什么会影响 LiDAR 建图和路径规划？

LiDAR scan 是在传感器坐标系下测到的，要融合到全局地图必须依赖 robot pose。如果 pose 有误差，同一个障碍物在不同帧里会被投到不同位置，地图上就可能出现变厚、偏移或重影。规划器再基于这个错误地图做 obstacle inflation 和 A*，路径结果也会受影响。所以定位质量会直接影响建图质量和规划可靠性。

## 13. 这个 demo 和真实 ROS2 / Nav2 / 无人船系统还有什么差距？

这个 demo 是纯 Python 教学版，没有 ROS2 topic、tf、launch，也没有真实传感器消息。LiDAR 是 2D 模拟，不是 PointCloud2；GNSS 没有经纬度转 ENU；IMU 没有完整姿态、重力补偿和 gyro bias。规划也不是 Nav2 的完整 costmap 和 controller，动态避碰没有 COLREGs。它的价值是把核心概念和数据链路跑通，为后续 ROS2 化和真实系统实现打基础。
