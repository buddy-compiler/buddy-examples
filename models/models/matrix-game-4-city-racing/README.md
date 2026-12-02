# Matrix-Game 4.0 City Racing

此目录提供 City Racing 的 GPU 参考模型入口。输入是赛车引擎输出的低模 RGB 视频，输出是 864 × 480 的生成视频。首帧取自官方赛车参考图，此后每个潜帧对应四个 RGB 帧。游戏引擎负责车辆、行人和碰撞。Buckyball 芯片编译与 NPU 推理尚待验证。

## 模型和权重

赛车检查点含 825 个 BF16 张量、5,001,016,512 个参数，文件大小为 10,002,122,224 字节。下载器会一并获取编码器、分词器、两档视频编解码器、参考图和游戏资产。两个固定版本的官方清单提供逐文件大小和 SHA256。赛车检查点的 SHA256 为 `715b906586e5fd528d0387fd66c3e8574e92ef0183f5313a0b1bf3e6ee737d6d`。[权重与许可证](https://huggingface.co/Skywork/Matrix-Game-4.0/tree/2c53100457da7abcf0e966f75637c644d3423a63) · [模型清单](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/releases/models.json) · [游戏清单](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/releases/game-assets.json)

## 准备与离线推理

以下命令在 Linux 上执行，从包含本说明的目录开始。使用 Python 3.11 或 3.12 的虚拟环境，按官方安装说明选择和 NVIDIA 驱动相容的 PyTorch 构建。[安装说明](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/docs/installation.md)

```bash
recipe=$PWD
git clone https://github.com/SkyworkAI/Matrix-Game.git /path/to/Matrix-Game
git -C /path/to/Matrix-Game checkout --detach 51913b2bfa78a6d54de912b8348b1d318f4d36e2
export MATRIX_GAME_SRC=/path/to/Matrix-Game/Matrix-Game-4
export PYTHON="$(command -v python)"
"$PYTHON" -m pip install -e "${MATRIX_GAME_SRC}[inference,server,download]"
# 已有完整资源时可直接设置 MATRIX_GAME_RESOURCES，再执行 verify。
export MATRIX_GAME_RESOURCES=/path/to/racing-resources
bash "$recipe/run.sh" download
bash "$recipe/run.sh" verify
bash "$recipe/run.sh" render /path/to/low-poly.mp4 /path/to/new-output quality
```

`render` 接受低模视频和一个尚不存在的输出目录，生成 `rendered.mp4`、`render.json`。最后一项可选 `realtime`（TAEHV、一步去噪）或 `quality`（Wan VAE、两步去噪）。比较两档时使用相同输入和种子。在 A800 上，同一段 89 帧街景分别测得约 27 和 8.5 帧/秒离线处理速度。

## 复现改过的赛车试玩

`extras/racing-play.patch` 包含对固定源码的修改：松油门减速、撞墙回弹和侧滑、轻物件可推动、倒地行人离开视野后延迟回收，以及网页画质选项。行人须已远离玩家，撞倒至少 20 个模拟秒、连续离开镜头至少 8 秒才可回收。在镜头中再次看到行人会重新计时。这保证引擎中的行人状态，生成画面仍可能因遮挡漏画。

在上述固定源码检出上执行一次补丁，复用已有资源。原生引擎需要 C++20、CMake、SDL2、OpenGL、zlib 和 FFmpeg 开发包；网页串流还需按官方指南设置 MediaMTX、GStreamer 和相应端口。[赛车引擎说明](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/docs/racing.md) · [串流设置](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/docs/online.md)

```bash
git -C "$MATRIX_GAME_SRC/.." apply --check "$recipe/extras/racing-play.patch"
git -C "$MATRIX_GAME_SRC/.." apply "$recipe/extras/racing-play.patch"
"$PYTHON" "$recipe/extras/prepare_props.py" "$MATRIX_GAME_RESOURCES/racing/assets" \
  "$MATRIX_GAME_RESOURCES/racing/assets/local-light-props.json"
(cd "$MATRIX_GAME_SRC" && bash scripts/build_racing.sh -DRACING_ASSET_ROOT="$MATRIX_GAME_RESOURCES/racing")
bash "$recipe/run.sh" serve
```

在服务所在机器打开 `http://127.0.0.1:8025/`。可在开局前切换流畅（目标 24 FPS）或高画质（目标 8 FPS），勾选 **Reference + Render** 可同时检查引擎和模型。两档使用同一份赛车权重。补丁中的上游代码按 Matrix-Game 的 Apache-2.0 许可证分发，模型、编解码器和音频的各自许可与署名见[官方分发说明](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-4/THIRD_PARTY_NOTICES.md)。
