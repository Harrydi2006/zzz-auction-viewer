# 拍卖大亨实时看屏助手 · v132

玩《绝区零》拍卖大亨时，在小窗里看**哪张线索值得买、箱子大概值多少、竞价到哪儿该停**。支持大众场、新贵场和富豪场。助手只读取游戏窗口画面，所有操作都由你在游戏里完成。

**[下载 Windows 10 / 11 x64 离线版](https://github.com/LH0310/zzz-auction-viewer/releases/download/v132/AuctionViewer-v132-win-x64.exe)** · [发布页](https://github.com/LH0310/zzz-auction-viewer/releases/tag/v132) · [校验文件](https://github.com/LH0310/zzz-auction-viewer/releases/download/v132/SHA256SUMS)

> 非官方工具，未获得游戏运营方明确授权。即使只看屏、手动操作，也存在账号处罚风险。请先阅读[授权说明](RIGHTS.md)，仅在获准的环境中使用。

## 第一次用

1. **下载上面的 EXE**。文件没有代码签名，请核对发布来源和 SHA-256，遵循设备安全策略。
2. **双击启动**。首次运行会自动解压、校验模型并自检，请等小窗出现。以后双击同一个文件即可。无需管理员权限，也不用装 Python、Go、Rust 或 CUDA Toolkit。没有可用的 CUDA 驱动时会使用 CPU。
3. **切回游戏，进入拍卖大亨**。建议使用 16∶9 无边框窗口。看到小窗显示场次、角色和轮次后，先和游戏画面核对，再参考建议。

## 一局怎么看

以下截图用模拟数据展示 Windows 小窗，数字仅供演示。

### 线索竞拍时，先看黄色的那一张

![线索竞拍小窗，建议优先第 2 张，上限 28,000 币](docs/images/lot.png)

图中建议优先拍 **第 2 张**。游戏里的出价按钮是 **12,000 币**，建议上限是 **28,000 币**。两者相差的 16,000 币只是剩余加价空间。已经领先就不用再加，下一次出价会超过上限时就可以停了。

### 漏读了线索怎么办？

确认小窗已识别场次后，在游戏里打开 **已有线索 → 记录**。每页稍停，等小窗显示核实条数再往下滚。助手只补读完整可见的记录，重复的线索只算一次，数字冲突时保留原值。列表会挡住格盘和出价，关掉后再看更新的建议。

### 想核对识别结果，点右上角的小格盘

![展开的格盘，鼠标所指位置显示 A 级、2×2、战术装备](docs/images/board.png)

把鼠标移到色块上，可以查看位置、品质、尺寸和已识别的品类。图里选中的是一件占 **2×2 格的 A 级战术装备**。虚线框表示只确认了该格被占用，物品可能更大。再点一次格盘就能收起。

### 终拍时，把下一次出价和建议上限比一比

![终拍展开视图，现价 510 万，建议最高出价 610 万，货值中位数 620 万](docs/images/bid.png)

| 小窗里的数字 | 怎么看 |
| --- | --- |
| **最高出价 610 万** | 建议停手的上限。比如游戏下一档要出 620 万，就已经超过建议范围了。 |
| **现价 510 万 · 回本 77.0%** | 按 510 万成交、计入门票和已知花费时，模型估计有 77% 的概率回本。加价后要重新看，不能把这个概率套到 610 万上。 |
| **中位 620 万** | 模型估计箱子货值高于和低于这个数的可能性各占一半。 |
| **80% 区间 453.4 万～786.6 万** | 两条竖线之间是模型估计中间 80% 的货值范围，实际货值也可能落在区间外。 |

点 **展开** 可以看下方的详细数字。最下面一行表示如果下一笔由对手加价，对手可能加几档。所有估计都会随新线索和识别结果变化，不保证盈利。

## 小窗操作和常见问题

- **挡住游戏了**。拖动小窗空白处换位置，点「归位」恢复自动定位。
- **想回看上一局**。点「详情」打开本机回看页。点「×」退出助手。
- **一直显示「等待《绝区零》」**。确认游戏已打开并切回游戏窗口。显示「已连接 · 未见拍卖面板」时，说明已找到游戏，等拍卖面板出现即可。
- **角色或格盘对不上**。先等动画和遮挡消失。如果仍然不对，打开「设置」调整角色识别，必要时再点「清空本局并重新识别」。

<details>
<summary>查看设置截图，调整透明度、角色和提示音</summary>

![小窗设置，包含不透明度、角色识别、提示音和重新识别按钮](docs/images/settings.png)

点「设置」或右键点击小窗空白处。初次使用可以保留自动识别。想让小窗更透明，选 75%。想听提示音效果，点「试听」。调整后点「完成」。

</details>

<details>
<summary>公开版能识别什么？会保存截图吗？</summary>

公开版自带格盘和估值模型、三场统计模型、品类和角色分类器，支持线索、抢拍、终拍建议和本机历史学习。拍卖阶段通过文字识别判断。默认不含藏品原图特征，因此无法靠图片锁定具体藏品，结算明细和物品学习也会受限。详见[验证范围](VALIDATION.md)。

默认不保存截图，关闭性能采集和跨机协作。识别在本机完成，逐局记录保存在 `%LOCALAPPDATA%\AuctionTrainedDefault\logs`。反馈问题时请勿公开日志、账号、完整路径或含有玩家信息的截图。详见[隐私说明](PRIVACY.md)。

</details>

<details>
<summary>如何校验、排查启动问题或卸载离线版？</summary>

在下载目录打开命令提示符，运行以下命令，将输出与发布页的 `SHA256SUMS` 逐位核对。摘要可以检查文件是否发生变化，无法确认发布者身份。

```bat
certutil -hashfile AuctionViewer-v132-win-x64.exe SHA256
```

- 只做离线自检可运行 `AuctionViewer-v132-win-x64.exe --check`。
- 卸载时关闭小窗，删除 EXE 和 `%LOCALAPPDATA%\AuctionViewerReleases` 下对应的版本目录。设置、历史记录和学习数据按[隐私说明](PRIVACY.md)另行处理。
- 第三方依赖和许可见[构建说明](packaging/README.md)。

</details>

## 从源码运行

<details>
<summary>首次安装、手动配置和 CPU 模式（使用离线版可跳过）</summary>

在 Windows 10/11 x64 上，把源码 ZIP 完整解压到独立、可写的目录，避免覆盖旧版。双击 **Launch.cmd** 安装并启动。首次安装需要联网，之后可离线启动。只想安装和自检可以双击 **Install.cmd**。

优先使用已有的 Python 3.12 x64，需支持 Tk 和 venv。没有合适版本时，从 [Astral Python Build Standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215) 下载固定的 Windows 运行时，校验 SHA-256 后解压到当前目录的 runtime。pip 在 .venv 内安装依赖。不改系统 PATH，不注册开机启动，不下载游戏资料。首次安装后日常启动无需联网。

- 脚本运行受限时请遵守系统管理策略。已有带 Tk 的 Python 3.12 x64 时，也可在安装目录用命令提示符按下方步骤本地配置。
- “资源校验失败”时从可信来源重新解压。不要混装不同版本的模型或复制不明 DLL。摘要只能识别内容变化，不能确认文件发布者身份。
- 可在命令提示符中先执行 `set AUCTION_GRID_RUNTIME=cpu` 再执行 `Launch.cmd` 强制 CPU 识别。关闭后恢复默认。
- 安装目录移动后虚拟环境可能失效。请在新位置重新解压安装。卸载时关闭程序，移除安装目录。另行处理本机日志。

```bat
python -m venv .venv
.venv\Scripts\python.exe -I -m pip install --only-binary=:all: -r requirements.txt
.venv\Scripts\python.exe -I -m pip check
.venv\Scripts\python.exe -I -B -X utf8 setup_assets.py
.venv\Scripts\python.exe -I -B -X utf8 check.py
.venv\Scripts\pythonw.exe -E -s -B -X utf8 app\desktop.py
```

</details>

<details>
<summary>可选的本地图鉴导入</summary>

仅使用自己有权使用的输入。可在首次安装前放入同版本的专用资源 ZIP，或兼容的图鉴 ZIP。安装程序按顺序检查 AuctionViewer-v132-Resources-PRIVATE.zip、AuctionViewer-v132-Windows-PRIVATE.zip、auction-catalog.json、zzz-auction-main.zip，否则直接使用模型内的数值字段。安装器不会执行 ZIP 内脚本。完成安装后优先复用已校验的资源。

图鉴 ZIP 只应含一份 auction-catalog.json，图标放在该文件旁的 items/ 或 android/app/src/main/assets/img/items/，按图鉴顺序命名为 0.webp 到 354.webp。模型核对 355 件物品的品质、品类、尺寸和价格的顺序。不会保留图鉴原文、描述或外部链接。带图标时本机生成四组匹配特征，该路径未验证真实图标准确率。详见[来源及使用范围](RIGHTS.md)。

</details>
