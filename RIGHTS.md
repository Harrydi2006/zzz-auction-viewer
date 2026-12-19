# 发布前授权核对

**结论：暂缓公开发布实时程序、源码及配套资源。** 下列记录用于联系权利人和核查授权范围，不构成许可或法律意见。文件分包只隔离资料，无法消除实时辅助本身的协议风险。

| 对象 | 核查记录 | 公开前需解决的问题 |
| --- | --- | --- |
| 实时看屏和建议 | [国服游戏协议](https://webstatic.mihoyo.com/nap/event/puzzle/pz_96sslqhR_A/index.html?game_biz=nap_cn)涉及未经授权第三方程序的制作、使用、发布和传播，第三方软件定义涉及游戏优势。第二十六条另涉及游戏画面。 | 向运营方书面说明窗口采集、实时估值、竞价提示、历史学习、发布源码及安装包的范围，确认哪些允许。未找到只读、免费或开源的明确豁免。 |
| 物品图鉴及识别特征 | [CHanGO / MatthewHA233](https://github.com/MatthewHA233/zzz-auction#许可证和声明) 的代码为 GPL-3.0，其 [NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE) 明确排除游戏素材和数据，另列 DUKE 图鉴及类型图标来源。 | 核实原图、图鉴与派生特征的权利。不得把上游代码许可证套用到游戏资源。若复用受许可代码，另核对源码、署名和许可文本义务。 |
| 物品和线索表 | [ZenlessData 版本记录](https://git.mero.moe/dimbreath/ZenlessData/src/commit/ef3976edca6e7ede665a931085f2743ce65bf873) 的再分发权限未能确认。 | 核实表格与文字的来源和许可，或用独立且有权分发的输入重建。 |
| 场次统计 | [LLsetnow 对局数据](https://github.com/LLsetnow/ZZZ-Auction-Sim/tree/2621458e60dea962b81f56ac6e91e303cb6f4a81/data) 所在版本根目录和 data 目录未发现明确许可证。新贵和富豪场保留由其生成的件数、占格、价格联合行等。 | 取得相应许可或以获授权数据重建，尤其注意逐行统计与对局的对应关系。 |
| 画面和训练产物 | regions 含固定界面局部，vectors 含头像描述和品类模板，其他文件含图标匹配、识别权重和场次先验。 | 审核游戏和录像来源，分别确认模板、特征、权重和编译产物分发权限。不能仅凭转成数组判定有权公开。 |

资源清单见 assets.sha256。源码仓库不含这些文件，完整本地候选包包含全部文件。原生 CPU 和 CUDA 的对应源码位于 rust 与 cuda。第三方 Python 包由安装器从包索引安装，不捆绑解释器或依赖轮子。依赖许可可查 [NumPy](https://pypi.org/project/numpy/)、[OpenCV](https://pypi.org/project/opencv-python/)、[RapidOCR](https://pypi.org/project/rapidocr-onnxruntime/)、[ONNX Runtime](https://pypi.org/project/onnxruntime/)、[Windows Capture](https://pypi.org/project/windows-capture/) 和 [Pillow](https://pypi.org/project/pillow/)。若改为捆绑依赖，需另核查轮子、OCR 模型、传递依赖和随附声明。

本地候选版没有为自有代码指定开源许可。各方原有权利保留。公开前还需确定代码授权、重新审核依赖和素材清单，并使用无个人身份信息的提交历史和发布账号。
