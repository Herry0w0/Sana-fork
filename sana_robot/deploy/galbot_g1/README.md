# Galbot G1 真机推理客户端

连接远程 GPU 策略服务器（`sana_robot.deploy.server`）的 Galbot G1 真机推理客户端，仅依赖 `numpy`、`opencv-python` 与本机 `galbot_sdk`，不依赖 `torch`。

## 文件说明

| 文件 | 说明 |
|---|---|
| [protocol.py](protocol.py) | 复用 `sana_robot.deploy.client` 的 `SANAROBT` 二进制协议与 `resize_frame`，扩展可中断通信、延迟回调与 46D/35D 契约校验 |
| [robot.py](robot.py) | Galbot G1 硬件接口：3 路 RGB 采集、46D 原始物理量 `state` 拼接（含实时 TF 的 `torso_ros` + `SANA_FLANGE_AXES` 旋转与原始 12D 腕部力/力矩）、数据超时检查、运动安全限幅与高频线性插值 |
| [client.py](client.py) | 命令行主入口，支持 `--task 1\|2\|3` / `--instruction`、`--dry-run`、同步与 Memory-RTC 异步推理 |
| [test_client.py](test_client.py) | 协议、坐标系旋转、安全限幅、超时检查与线性插值单元测试 |

## 依赖与启动方式

在仓库根目录 `/home/galbot/jiangxirui/Sana-fork` 下使用启动脚本 `scripts/deploy/galbot_g1_client.sh`（自动注入 `/data/galbot/lib` 与 `PYTHONPATH`，并内置可选的 SSH 端口转发管理：脚本正常结束、报错退出或按 `Ctrl+C` 时均自动关闭隧道）。

### 方式 A：通过 `scripts/deploy/.env` 或环境变量自动拉起 SSH 隧道（推荐用于公网/远程服务器）

脚本会自动读取同目录下的 `scripts/deploy/.env`（已被 `.gitignore` 忽略，不会被 `git push` 提交），也可在命令行通过环境变量临时覆盖。配置好 `SANA_SSH_PASSWORD`（登录密码或私钥口令）或 `SANA_SSH_KEY`（私钥路径）后，直接运行即可自动建立 `127.0.0.1:8000 -> 远端 127.0.0.1:8000` 端口转发，无需手动传 `--host`：

```bash
cd /home/galbot/jiangxirui/Sana-fork

# 1. --dry-run 联调验证（发送真实传感器数据，不下发执行器命令；退出自动关闭隧道）
bash scripts/deploy/galbot_g1_client.sh --task 1 --dry-run --control-steps 96

# 2. 正式真机运行（按 Ctrl+C 会先停止底盘并断开 SDK，随后自动关闭隧道）
bash scripts/deploy/galbot_g1_client.sh --task 1
```

也可改用 SSH 私钥文件（若有私钥口令可同时设置 `SANA_SSH_PASSWORD`）：

```bash
export SANA_SSH_KEY="$HOME/.ssh/id_ed25519"
bash scripts/deploy/galbot_g1_client.sh --task 1 --dry-run
```

常用隧道环境变量（推荐存放在 `scripts/deploy/.env` 中）：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `SANA_SSH_TUNNEL` | `auto` | `auto`（设置密码/私钥/主机时自动开启）、`1`（强制开启）、`0`（强制关闭） |
| `SANA_SSH_HOST` | 空（必填） | SSH 跳板/GPU 服务器地址 |
| `SANA_SSH_PORT` | `22` | SSH 端口 |
| `SANA_SSH_USER` | 当前 `$USER` | SSH 用户名 |
| `SANA_SSH_PASSWORD` | 空 | SSH 登录密码或私钥口令（通过 `SSH_ASKPASS` 从环境变量读取，不落盘、不进命令行） |
| `SANA_SSH_KEY` | 空 | SSH 私钥文件路径 |
| `SANA_LOCAL_PORT` | `8000` | 本机转发端口（若显式传了 `--port`，自动与之对齐） |
| `SANA_REMOTE_PORT` | `8000` | 远端 `sana_robot.deploy.server` 监听端口 |

### 方式 B：局域网直连或手动隧道（不设置隧道环境变量）

```bash
cd /home/galbot/jiangxirui/Sana-fork

# --dry-run 联调验证
bash scripts/deploy/galbot_g1_client.sh \
    --host <GPU_IP> --port 8000 \
    --task 1 \
    --dry-run \
    --control-steps 96

# 正式真机运行（Task 1 / 2 / 3）
bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 1
bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 2
bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 3 --no-chassis
```

> 启动正式真机运行前请确认急停开关在手边，双臂与底盘左转区域无障碍物；正式模式默认先执行起始位姿复位并等待人工回车确认，按 `Ctrl+C` 可随时停止底盘并保持机械臂位置。

## 常用参数

- `--image-encoding {auto,jpeg,raw}`（默认 `auto`）与 `--jpeg-quality 92`：传输图像编码方式；远端 `server.py` 支持 JPEG 时自动使用 JPEG 压缩传输（单帧约 40~65 KB，旧版服务端自动回退 raw RGB）。
- `--sync-push`：关闭后台异步 `push_frame` 线程，改为主循环同步发送（默认启用后台异步有序发送，避免网络抖动阻塞 30 Hz 控制节拍）。
- `--startup-policy {smooth,reject}`（默认 `smooth`）与 `--startup-jump-threshold-rad 0.25`：首帧关节偏差超过阈值时平滑过渡（期间底盘角速度置 0）或直接拒绝执行。
- `--dispatch-hz 120`（默认 `120` Hz；设为 `30` 关闭插值）：在 30 Hz `command` 与 `following` 之间做线性插值下发双臂关节目标。
- `--max-joint-delta-rad 0.05`：单步（30 Hz）最大关节角变化限幅。
- `--no-chassis` / `--chassis-max-wz 0.6` / `--chassis-deadzone 0.02`：底盘转动开关、角速度限幅与小信号死区。
- `--hard-raw-force-limit-n 120`：双腕原始三维合力停机阈值（N，设为 0 关闭）。
- `--max-camera-age-s 0.5` / `--max-state-age-s 0.25` / `--max-tf-age-s 0.25` / `--max-ft-age-s 0.25`：相机、关节、TF 与腕部力/力矩数据延迟超时上限，超时立即停车报错。
- `--no-start-pose` / `--skip-leg-reset` / `--no-confirm`：跳过起始位姿复位、腿部复位或启动前人工确认。
- `--dump-frames-dir output/galbot_g1_frames`：保存采集到的 RGB 图像（PNG）供离线核对视角与通道。
