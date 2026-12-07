# S100P ROS 2 机械臂底层与抓放 / 拉抽屉 / 桌面整理栈

本目录包含在 **RDK S100P**（`/root/agx_arm_ws/`）上运行的 PiPER-X 机械臂控制、双目 RGB-D 视觉标定、动态抓放、抽屉操作与多物体桌面整理源码（不含模型权重文件 `.onnx` / `.hbm` 及任何密钥）。

## 模块结构

| 目录 | 功能说明 |
|---|---|
| `grasp_anything/` | 动态抓放与桌面整理主栈：`rrt_grasp.py`（VLM + BPU YOLOE + Grasp-Anything + 多规划器双向 RRT + 12角桌面避障 + 50Hz 关节力矩/电流超载自动回退）、`traj_smooth.py`（7段 $C^2$ S曲线 100 Hz 时间参数化）、`cloud_scene.py`（实时深度点云体素避障与上层拉手保护）、`push_declutter.py`（夹爪开合轴空桌面侧推清障）、`work_zone.py`（7 cm 半径多点工作区放置）、`tidy_desk.py`（VLM 优先发现 + VLM 自主主动视觉巡视 + BPU YOLOE 跟踪的多物体桌面整理） |
| `drawer_pull/` | 平行拉/关抽屉与放入抽屉模块：`drawer_pull.py`（近景锚定防跳格、前景深度分位捏合、严格水平直线轨迹）、`put_in_drawer.py`（抓起放入抽屉 + 上层拉手 FCL 防撞 + 居中高位释放）、`drawer_memory.py`、`fast_kdl.py` |
| `wrist_camera/` | 腕部 Orbbec Gemini 305 RGB-D ROS 2 节点、法兰反馈与 eye-in-hand ChArUco 手眼标定网页 |
| `top_camera/` | 俯拍 Orbbec Gemini 335 RGB-D ROS 2 节点与 eye-to-hand 标定网页 |
| `palm_servo/` | 掌心检测与实时人手跟踪模块 + 低速安全回零工具 `tools/home_slow.py` |
| `trajectory_overlay/` | `s100p_trajectory` 100 Hz MoveIt 硬件轨迹桥接 C++ 包 |

## 快速入口（在 RDK S100P `/root/agx_arm_ws/` 下）

```bash
# 动态抓放到工作区 / 盒子
/root/agx_arm_ws/grasp_anything/task.sh pick-place <物品> 工作区
/root/agx_arm_ws/grasp_anything/task.sh record-work-zone

# 拉/关抽屉 & 将物体放入抽屉
/root/agx_arm_ws/drawer_pull/task.sh pull 右中
/root/agx_arm_ws/drawer_pull/task.sh put <物品> 右中

# 多物体桌面整理（VLM 自主移动摄像头巡视 + BPU YOLOE 逐个跟踪）
/root/agx_arm_ws/grasp_anything/task.sh plan-tidy --skip-scan
/root/agx_arm_ws/grasp_anything/task.sh tidy --max-views 4
```

> 说明：所有大模型 API 密钥仅通过环境变量（`DDC_VLM_API_KEY` 等）读取；模型权重（`grasp_anything.onnx/.hbm`、`depth_anything_v2_small.hbm`、`palm.onnx/.hbm`、板载 `yoloe_11s_seg`）需按官方来源自行部署至对应 `model/` 目录，不随本仓库分发。
