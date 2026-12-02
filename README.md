# AdaShareGS2UE

面向 **UE 5.8 / Windows（DirectX 12 + SM6）** 的 AdaShareGS 原生 C++ 4DGS 流式播放器插件。

> 当前为开发版本。VR 性能优化、可见点压缩及局部闪烁问题仍在验证中；不能保证所有场景稳定实时运行。

本仓库仅包含插件源码和资源，不包含 UE 项目、测试场景、码流样本或编译好的二进制文件。渲染模块基于 OpenSplat4D 的实现；许可证见 [LICENSE](LICENSE)。

## 主要特性
- **原生 C++ 压缩码流直解（默认）**：直接读取 AdaShareGS 压缩目录（`reference_frame0.npz` + `motion_NNN.bin` + `opacity_NNN.bin` + `fullattr_NNN.bin` + `regfull_NNN.bin`），零 Python/PyTorch 依赖，帧 0 内存快照缓存，后台顺序预取解码，无需离线展开成 GB 级 PLY。
- **零重建原地 GPU 更新**：通过持久化 `BUF_Dynamic` 64B float32 `FloatSplatBuffer` + Float16 `SHBuffer` 原地更新每一帧，避免逐帧重建 `SceneProxy` 与二次量化抖动。
- **默认相机自动对齐**：支持自动读取码流目录内的 `default_camera.json` 或 `cameras.json`（优先 `cam00`），在 `A4DGSPreviewGameMode` 运行时自动将玩家初始视角对齐到场景默认相机位姿。
- **近处浮游片与动态观感保护**：
  - `gs.WriteVelocity`（默认 `0`）：关闭透明点对 UE `VelocityTexture` 的强行覆写，消除转头时 TSR/MotionBlur 产生的透明糊斑；
  - `gs.NearCullDistance`（默认 `20.0` cm）：标准 3DGS 近平面剔除；
  - `gs.MaxScreenAxisNDC`（默认 `2.0`）：贴脸超大点剔除；
  - `gs.FloaterMaxOpacity`（默认 `0.15`）/ `gs.FloaterMaxScreenAxisNDC`（默认 `0.35`）：剔除覆盖大面积屏幕的低透明度浮游片；
  - `gs.MinOpacity`（默认 `0.005`）：最低不透明度阈值；
  - `gs.CompositeColorMode`（默认 `0`）：精确 sRGB→Linear + 柔化 InverseACES + UE `PreExposure`。

## 使用方式
1. 将仓库放到 UE 项目的 `Plugins/AdaShareGS2UE` 目录，启用插件并编译项目。
2. 准备兼容的 AdaShareGS 码流目录；测试数据需要自行提供。默认目录 `Saved/My4DGS/flame_steak_baseline_300` 相对于 UE 项目目录。
3. 在关卡中放置 `4DGSPlayerActor`，在 Details 中将 `Frames Directory` 指向码流目录。
4. 点击 **Play**，在 Details 的 `AdaShareGS -> Stats` 下可查看 `PlaybackMode`、`LastFrameLoadMs`、`ActualPlaybackFPS` 与 `CurrentSplatCount`。若使用插件自带的 `4DGSPreviewGameMode`，可自动对齐数据中的默认相机。
5. PC VR 可通过 OpenXR 和支持的头显串流运行；性能和兼容性仍需针对目标设备验证。

## 自动化测试
在 Session Frontend 运行 `AdaShareGS.Bridge`，包含 `AdaShareGS.Bridge.NativeBitstreamMatchesReference`（核对原生 C++ 解码器与 Linux 参考结果精度及每帧解码耗时）。

