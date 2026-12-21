# 资源来源与授权风险

**未获得游戏运营方对实时助手的明确授权。使用、传播可能带来账号和协议风险。** 下列记录用于联系权利人和核查授权范围，不构成许可或法律意见。文件分包只隔离资料，无法消除实时辅助本身的协议风险。

| 对象 | 核查记录 | 授权风险及注意事项 |
| --- | --- | --- |
| 实时看屏和建议 | [国服游戏协议](https://webstatic.mihoyo.com/nap/event/puzzle/pz_96sslqhR_A/index.html?game_biz=nap_cn)涉及未经授权第三方程序的制作、使用、发布和传播，第三方软件定义涉及游戏优势。第二十六条另涉及游戏画面。 | 向运营方书面说明窗口采集、实时估值、竞价提示、历史学习、发布源码及安装包的范围，确认哪些允许。未找到只读、免费或开源的明确豁免。 |
| 物品图鉴及识别特征 | [CHanGO / MatthewHA233](https://github.com/MatthewHA233/zzz-auction#许可证和声明) 的代码为 GPL-3.0，其 [NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE) 明确排除游戏素材和数据，另列 DUKE 图鉴及类型图标来源。 | 核实原图、图鉴与派生特征的权利。不得把上游代码许可证套用到游戏资源。若复用受许可代码，另核对源码、署名和许可文本义务。 |
| 物品和线索表 | [ZenlessData 版本记录](https://git.mero.moe/dimbreath/ZenlessData/src/commit/ef3976edca6e7ede665a931085f2743ce65bf873) 的再分发权限未能确认。 | 核实表格与文字的来源和许可，或用独立且有权分发的输入重建。 |
| 场次统计 | [LLsetnow 对局数据](https://github.com/LLsetnow/ZZZ-Auction-Sim/tree/2621458e60dea962b81f56ac6e91e303cb6f4a81/data) 所在版本根目录和 data 目录未发现明确许可证。新贵和富豪场的原始联合行仅用于内部对照，默认版使用统计参数与分箱结果。 | 取得相应许可或以获授权数据重建，尤其注意逐行统计与对局的对应关系。 |
| 画面和训练产物 | regions 含固定界面局部，vectors 含头像描述和品类模板，其他文件含图标匹配、识别权重和场次先验。 | 审核游戏和录像来源，分别确认模板、特征、权重和编译产物分发权限。不能仅凭转成数组判定有权公开。 |

## 藏品识别来源与版权

《绝区零》（Zenless Zone Zero）及游戏内藏品名称、图片、图标和相关游戏内容的权利归米哈游（miHoYo / HoYoverse）及相应权利人所有。本项目为非官方工具，与游戏运营方无隶属关系。

图鉴资料来源见 [CHanGO / MatthewHA233 的 ZZZ 拍卖助手](https://github.com/MatthewHA233/zzz-auction) 及其 [NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE)。该项目注明图鉴来自 [DUKE 绝区零工具站](https://dukezzz.com/) 的[拍卖图鉴目录](https://github.com/dotty77/dukezzz-pages-test/tree/codex/pages-test/docs/assets/auction)。感谢上述项目整理资料。

| 默认安装中的文件 | 用途与来源 |
| --- | --- |
| `trained/names.json` | 355 件藏品的名称，沿用内部研究版的图鉴顺序。 |
| `trained/fingerprints.npz`、`trained/items23.npz` | 由内部研究版保存的两组图标数值特征，用于实时识别和结算核对。 |
| `trained/s_catalog.npz`、`trained/z_catalog.npz` | 项目从游戏图鉴画面提取的 S、Z 级多姿态匹配特征。 |
| `trained/z_poses.npz` | 项目从已复核的游戏画面提取的 Z 级补充姿态特征。 |

以上文件不包含藏品原图。本项目代码许可证不涵盖游戏素材和图鉴数据。来源标注不代表权利人授权，名称和派生特征的再分发许可仍待确认。

## 运行资源与依赖

默认版资源见 trained.sha256。完整安装资源见 assets.sha256。dev-147 端测包另含内部 v144 的 regions.npz（游戏录像的固定界面局部及零币字形）、vectors.npz（头像描述与品类模板）、cells.npz 和 edges.npz（格盘备用模型）。固定界面参考取自 BV1nmkXzgEvE 等研究素材。游戏内容及录像权利归各自权利人，尚未确认上述材料的公开再分发许可。原生 CPU 和 CUDA 的对应源码位于 rust 与 cuda，估值权重内核为 trained/weight.ptx。离线 EXE 包含解释器与依赖，见[随附声明](packaging/README.md)。源码版由安装器从包索引安装。依赖许可可查 [NumPy](https://pypi.org/project/numpy/)、[OpenCV](https://pypi.org/project/opencv-python/)、[RapidOCR](https://pypi.org/project/rapidocr-onnxruntime/)、[ONNX Runtime](https://pypi.org/project/onnxruntime/)、[Windows Capture](https://pypi.org/project/windows-capture/) 和 [Pillow](https://pypi.org/project/pillow/)。若改为捆绑依赖，需另核查轮子、OCR 模型、传递依赖和随附声明。

## 代码许可范围

本仓库中 LH0310 有权授权的自研程序代码及其对应的编译产物采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)，包括 v136、v138 和 v139 发布包中的相应代码。许可标识为 `LicenseRef-MITNC-1.0`。文本取自[上游模板](https://github.com/the-shop/mitnc)，仅替换版权署名。

除第 2 条列出的排除主体外，使用者可以依许可修改、商用和分发代码。分发时请附上完整 LICENSE，衍生作品须保留第 2 条的限制。独立用户为自身、与 Anthropic 无关的目的选择工具时，适用第 2(c) 条。具体条件以英文许可原文为准。

这项授权不涵盖随包提供的模型权重、统计先验、游戏素材、图鉴数据或第三方组件。第三方组件沿用各自许可。未明确授权的内容不因与代码一同发布而获得额外授权。

## 同类工具的处理方式

- [auction-tycoon 的 ASSETS.md](https://github.com/yyRobin1134/auction-tycoon/blob/HEAD/auction_tycoon/ASSETS.md) 逐项说明图鉴特征、样本和模型的来源，单独声明其识别数据的分发授权。该项目的许可不能转授给本项目。
- [MatthewHA233 的 NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE) 把代码和素材分开，说明了图鉴、图片、类型图标的来源。其 [特征构建脚本](https://github.com/MatthewHA233/zzz-auction/blob/main/tools/make-art.py) 展示了按编号处理图标的方法。本项目独立实现特征生成。
- [ZZZGG](https://github.com/SangonomiyaSomi/ZZZGG) 将设置和统计留在用户电脑上，列明图鉴来源。[GenshinSubtitles](https://github.com/Masker00/GenshinSubtitles) 将首装数据准备与运行分开，校验输入并复用索引。本项目只接收用户有权使用的本地输入，不内置远程拉取地址。

## 模型版分发核对

默认版包含研发过程中得到的模型、统计参数、自编译原生模块和对应的 Rust、CUDA 源码。格盘网络由项目独立训练，已比对训练导出。now59a 是研究项目的既有模型，附有 355 项品质、品类、尺寸及价格输入，不能把它描述为只含神经网络权重。该模型从导出文件加载，未从头重训核验其完整来源。

统计模型保留场次的数值分布、品质件数组合、分箱统计和拟合系数。部分统计源自上表的外部数据及本地观察。未包含玩家标识、对局编号、时间序列、完整实局记录或用户历史日志。训练和汇总不自动解决底层素材、数据来源或游戏协议的限制。公开前仍需按实际授权审查这些衍生产物以及 CPU 与 GPU 运行依赖。

源码版运行时按需下载 [Astral CPython Windows 构建](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215)，由安装器核对固定摘要。不要将安装后的解释器、依赖和日志重新打包。两种配置均非官方授权声明，安装器自检通过也不表示可公开分发。

## dev-142 默认锁价功能的授权核查

本次核查结论为待确认。内部分支上的测试不表示已取得公开分发许可。

- [上游 NOTICE 第 1、2 节](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE)将游戏名称、图片和图鉴数据与程序代码区分，并将缩略特征列在图鉴相关文件中。[DUKE 镜像](https://github.com/dotty77/dukezzz-pages-test)中查到的许可文件针对 vendor 下的依赖，未找到覆盖拍卖图鉴的再分发条款。不能由其他项目使用同样数据推定本项目也得到许可。
- 研究仓库中的 S、Z 图鉴姿态由项目工具处理，另有经复核的游戏画面姿态。名称和基础匹配特征从旧版研究快照继承，文件摘要与内部版本一致只能验证文件来源，不能证明具备转授权。此次未找到涵盖这些文件的权利人许可。
- [国服游戏协议](https://webstatic.mihoyo.com/nap/event/puzzle/pz_96sslqhR_A/index.html?game_biz=nap_cn)对未经授权的第三方程序及游戏画面使用提出限制。需要分别确认实时识别及竞价建议能否提供、能否随开源代码与离线安装包分发名称和数值特征，以及接收者能否复制和再分发。确认时应说明不读取内存、不自动操作、在本机处理和不随包提供原图等实际行为。
