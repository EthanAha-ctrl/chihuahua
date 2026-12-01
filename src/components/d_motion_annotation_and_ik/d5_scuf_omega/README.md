|实体按键|键盘键|
|---|---|
|左背面内侧|P|
|左背面外侧|L|
|右背面内侧|O|
|右背面外侧|K|
|左 SAX|I|
|右 SAX|J|
|G1|U|
|G2|H|
|G3|V|
|G4|B|
|G5|N|

---

| 类型   | 输入          | 功能                 | 状态                    |
| ---- | ----------- | ------------------ | --------------------- |
| 左摇杆  | 前推／后拉       | 左后脚前移／后移           |                       |
| 左摇杆  | 左推／右推       | 左后脚左移／右移           |                       |
| 右摇杆  | 前推／后拉       | 右后脚前移／后移           |                       |
| 右摇杆  | 左推／右推       | 右后脚左移／右移           |                       |
| 方向键  | ↑／↓         | 左前脚前移／后移           |                       |
| 方向键  | ←／→         | 左前脚左移／右移           |                       |
| 正面键  | △／×         | 右前脚前移／后移           |                       |
| 正面键  | □／○         | 右前脚左移／右移           |                       |
| 左肩键  | L1          | 左侧最近操作腿：脚端上升       |                       |
| 左扳机  | L2          | 左侧最近操作腿：脚端下降       |                       |
| 右肩键  | R1          | 右侧最近操作腿：脚端上升       |                       |
| 右扳机  | R2          | 右侧最近操作腿：脚端下降       |                       |
| 背键   | 左外背键        | 腰部向左转（yaw）         |                       |
| 背键   | 右外背键        | 腰部向右转（yaw）         |                       |
| 背键   | 左内背键        | 腰部向上弯（pitch）       |                       |
| 背键   | 右内背键        | 腰部向下弯（pitch）       |                       |
| IMU  | 手柄左右转动      | 颈部 yaw，按相对校准姿态映射   | 待验证                   |
| IMU  | 手柄抬起／低下     | 颈部 pitch，按相对校准姿态映射 | 待验证                   |
| 侧键   | 左 SAX       | 按住：爪口打开；松开保持       | 按 comment 调整，待 review |
| 侧键   | 右 SAX       | 按住：爪口闭合；松开保持       | 按 comment 调整，待 review |
| G 键  | G1          | 未分配，取消颈部控制         | 按 comment 调整          |
| G 键  | G2          | 未分配，取消颈部控制         | 按 comment 调整          |
| G 键  | G3          | 未分配，取消爪口控制         | 按 comment 调整          |
| G 键  | G4          | 未分配，取消爪口控制         | 按 comment 调整          |
| G 键  | G5          | 撤销最近一次编辑           |                       |
| 摇杆按压 | L3：左摇杆垂直按下  | 最近操作腿：趾关节弯曲        | 待确认                   |
| 摇杆按压 | R3：右摇杆垂直按下  | 最近操作腿：趾关节伸展        | 待确认                   |
| 功能键  | Options | 暂停／继续仿真        |                       |
| 功能键  | Create      | 开始／结束录制            |                       |
| 触控板  | 按下          | 保存当前全身关键帧          |                       |
| 触控板  | 左滑／右滑       | 暂停时：前一个／后一个关键帧     |                       |
| 系统键  | PS          | 系统保留               |                       |
| 配置键  | Profile     | 硬件配置；操作期间固定，不用于动作  |                       |


当前 open issues 如下：

|项目|尚待确定|
|---|---|
|同模式输入兼容性|IMU、独立 extra keys、触控板滑动能否在同一设备模式下同时读取；到货后测试 PC／PS5 模式及有线／接收器连接。|
|运行平台|macOS 已验证；Linux 已可构建，实机读取待验证（见“构建与运行”）；Windows 未支持。|
|额外键持续与并发输入|按住／释放是否正确上报；多个额外键与摇杆同时操作时是否冲突、丢事件。|
|触控板与 Create 独立性|两者能否分别绑定“保存关键帧”和“录制”，同时读取滑动，避免固件默认映射造成重复触发。|
|IMU 颈部控制|数据可读取后，确定校准、角度比例、漂移处理，以及冻结／重新定中的操作。|
|SAX 爪口控制|左 SAX 打开、右 SAX 闭合已按您的 comment 纳入，尚待最终确认。|
|趾关节控制|L3／R3 分别弯曲／伸展最近操作腿的方案尚待确认；它们是左右摇杆的按压键。|
|最近操作腿的边界规则|同侧前后腿同时操作时如何判定；趾关节使用的全局最近腿如何判定。已确认的升降期间锁定规则保留。|
|控制参数|摇杆死区、移动速度、按键变化速度、扳机曲线，以及限位／不可达时的停止规则。|
|动作数据与执行接口|关键帧插值、录制内容、接触标注、IK 到扭矩控制及 RL 导出契约尚未完成详细设计与 sign-off。|

G1–G4 暂时空置，不承担运动操作。
---

## 构建与运行

程序支持 macOS 与 Linux（x86_64）。两个平台使用同一份 C# 源码、同一份 `packages.lock.json`（Avalonia 11.3.23 及其传递依赖）、同一版本的 .NET SDK（9.0.101，由 `global.json` 固定，不允许前滚），原生库取自同一组源码包：HIDAPI 0.15.0 与 libusb 1.0.29，按相同的 SHA-256 校验。平台之间的差别限于原生库的编译方式与设备访问权限。

| 项目 | macOS | Linux |
| --- | --- | --- |
| 原生库构建 | `./build_native.zsh` | `./build_native.sh` |
| HIDAPI 后端 | IOKit（`mac/hid.c`） | hidraw（`linux/hid.c`） |
| 产物（位于 `.tools/omega-native/`） | `libhidapi.dylib`、`libusb-1.0.dylib` | `libhidapi.so`、`libusb-1.0.so` |
| .NET SDK | 9.0.101（本机安装） | 9.0.101，由 `build_native.sh` 按 SHA-512 校验后装入 `.tools/dotnet/` |
| 设备访问权限 | 向启动程序授予 Input Monitoring | 安装 `60-scuf-omega.rules` |
| PC 模式下的 5 号接口 | 直接认领 | 内核的手柄驱动先行绑定该接口；程序认领时由 libusb 暂时解除绑定，释放后自动恢复 |

Linux 上的一次性准备（需要管理员权限）：

```bash
sudo dnf install systemd-devel
sudo cp 60-scuf-omega.rules /etc/udev/rules.d/ && sudo udevadm control --reload && sudo udevadm trigger
```

前者提供 `libudev.h`，HIDAPI 的 hidraw 后端与 libusb 的设备发现均依赖它；后者使当前登录用户无需 root 即可打开手柄的 HID 接口与 USB 设备。规则安装后须重新插拔手柄。

构建与运行（在本目录内）：

```bash
./build_native.sh                                   # macOS 上为 ./build_native.zsh
DOTNET=../../../../.tools/dotnet/dotnet             # macOS 上为 dotnet
$DOTNET restore --locked-mode
$DOTNET build --no-restore
$DOTNET bin/Debug/net9.0/OmegaViewer.dll            # 监视窗口
$DOTNET bin/Debug/net9.0/OmegaViewer.dll --probe 5  # 无窗口采集 5 秒并打印报文统计
```

`restore --locked-mode` 在依赖解析结果与 `packages.lock.json` 不一致时报错，两个平台由此取得相同的包版本。

Linux 路径的验证状态：构建通过；未接手柄时 `--probe` 报告未找到设备并以非零状态退出。HID 报文读取、厂商协议握手、IMU 与 5 号接口的认领及归还尚未在实机上验证。
