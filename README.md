# 拍卖大亨实时看屏助手 · v131

非官方 Windows 工具，使用和传播需先核对[授权说明](RIGHTS.md)。未获得游戏运营方的明确授权。即使只读取画面、手动操作，也存在账号处罚风险。

## Windows x64 离线版

在仓库的 **Releases** 中选择 `AuctionViewer-v131-win-x64.exe`，校验同页的 SHA-256 后双击。首次运行会把程序解压到 `%LOCALAPPDATA%\AuctionViewerReleases` 的版本目录，校验模型并自检。无需管理员权限、系统 Python、Rust、CUDA Toolkit 或联网下载依赖。以后双击同一文件即可启动。无可用 CUDA 驱动时使用 CPU。

此版本没有代码签名。请核对来源和校验值，遵循设备安全策略。如只需离线自检，在命令提示符中运行 `AuctionViewer-v131-win-x64.exe --check`。卸载时先关闭小窗，移除 EXE 和相应版本目录，历史记录按[隐私说明](PRIVACY.md)另行处理。依赖与许可见[构建说明](packaging/README.md)。

## 从源码运行

1. 在 Windows 10/11 x64 上，把 ZIP 完整解压到独立、可写的目录。不要覆盖旧版。
2. **双击 Launch.cmd**。首次运行会准备 Python、安装依赖、校验模型、建立本地数据、自检并打开小窗。首次安装需要联网。无需手动找图鉴、安装 Python 或复制模型。仅想安装和自检可双击 Install.cmd。
3. 在已获允许的环境中，看到等待提示后切回目标窗口。建议使用 16∶9 无边框。读取不稳定时等待核对。由玩家自行选角、购买线索、竞价和确认。

助手通过 Windows Graphics Capture 读取匹配窗口，识别格盘、品质、品类、角色、线索和价格，显示货值分布、回本概率、线索建议、抢拍与终拍建议。支持大众、新贵和富豪场。可点击格盘展开，打开本地详情页回看。关闭小窗退出。游戏更新、动画遮挡、缩放和识别错误都可能造成误判，结果不保证盈利。

## 功能范围

| 配置 | 开箱可用的功能 | 已知差异 |
| --- | --- | --- |
| 默认模型版 | 原版格盘网络、估值网络、三场统计模型、CPU 和 CUDA 加速、品类和角色分类、实时建议、历史学习 | 阶段采用 OCR。使用训练得到的角色与品类分类器。无藏品原图特征时不按图片锁定具体物品，结算明细和物品学习会受限。 |
| 内部对照配置（未发布） | 加载额外的原版模板、物品特征、场次资源与旧视觉回退，安装流程相同 | 含分发权限待核对的素材和数据，仅供本地验证，请勿上传。 |

两种配置均不带原用户日志、账号、设置、机器地址或双机服务端。默认关闭图像存盘、性能采集和跨机协作。不会自动继承其他人的历史学习结果。详情见[隐私](PRIVACY.md)和[验证范围](VALIDATION.md)。

## 源码版安装细节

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

## 源码版可选图鉴导入

仅使用自己有权使用的输入。可在首次安装前放入同版本的专用资源 ZIP，或兼容的图鉴 ZIP。安装程序按顺序检查 AuctionViewer-v131-Resources-PRIVATE.zip、AuctionViewer-v131-Windows-PRIVATE.zip、auction-catalog.json、zzz-auction-main.zip，否则直接使用模型内的数值字段。安装器不会执行 ZIP 内脚本。完成安装后优先复用已校验的资源。

图鉴 ZIP 只应含一份 auction-catalog.json，图标放在该文件旁的 items/ 或 android/app/src/main/assets/img/items/，按图鉴顺序命名为 0.webp 到 354.webp。模型核对 355 件物品的品质、品类、尺寸和价格的顺序。不会保留图鉴原文、描述或外部链接。带图标时本机生成四组匹配特征，该路径未验证真实图标准确率。详见[来源及使用范围](RIGHTS.md)。
