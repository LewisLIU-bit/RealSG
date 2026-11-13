# RealSG使用与环境

唯一建图入口`/home/lewisliu/RealSG/run_realsg.sh`，内部执行`scannet/script/run_scene.py`。数学/接口/验收见[主建议报告](SCENE_GRAPH_IMPROVEMENT_PROPOSAL.md)。

## 环境与必要资产

Ubuntu-D使用`/home/lewisliu/miniconda3/envs/scannet-sg/bin/python`。现成环境包括PyTorch/CUDA、Open3D、NumPy/SciPy、Pillow/OpenCV、Transformers、SentenceTransformers及OpenAI客户端。当前主链使用SAM2.1 AMG无类别掩码、MV3DIS、DINOv3及GPT逐对象识别，不在建图中调用GroundingDINO具名掩码流程；不使用旧completion/VLPart/YOLOE虚拟环境。

- `checkpoints/sam2/sam2.1_hiera_large.pt`及`scannet/script/thirdparty/sam2/`。
- 主流程依赖位于 scannet/script/thirdparty/MV3DIS/、sam2/ 与 aq3d_segmentator/。首次部署时，按 AQ3D Segmentator README 在当前 PyTorch 环境编译 csrc/build/libsegmentator.so。
- SAM2.1、DINOv3 和 SentenceTransformer 权重位于仓库外的本机模型目录；运行记录写入其 SHA，不将权重或密钥提交到仓库。
- `/home/lewisliu/.cache/torch/sentence_transformers/sentence-transformers_all-MiniLM-L6-v2`。

运行记录绑定代码/权重/配置SHA。本机第三方有兼容补丁，不直接覆盖checkout。`./run_realsg.sh --help`只显示帮助。

## 输入与采帧

1. 解压3RScan扫描根（含`sequence/`）或直接`sequence/`：`frame-N.color.jpg`、`frame-N.depth.pgm/png`、`frame-N.pose.txt`和`_info.txt`。
2. ScanNet导出根：`sceneXXXX_XX.txt`和`exported/{color,depth,pose}/`，同帧数字名对应。
3. 已标定通用RGB-D：`color/`或`rgb/`、`depth/`、`pose/`，同帧数字名对应，附`_info.txt`；`calibration.json`可显式提供`scannet_sg_info_text`。

当前adapter要求针孔内参、identity RGB/depth外参、camera-to-world刚体位姿、uint16光轴Z深度与显式单位比例；不支持的标定需适配，不能猜。GT/对应和holdout不参与生成。

```bash
/home/lewisliu/RealSG/run_realsg.sh --input /absolute/scan --output /absolute/new_product
```

默认`--stride 3 --holdout-count 12`、1cm source。`--check-inputs`只核输入，不调用模型，也不代表建图完成。输出必须新目录，不覆盖成品。

## GPT配置

读取项目`/home/lewisliu/RealSG/.gpt-vision.local.json`，沿用既有私有凭据。当前配置通过`api_key_file`读取`/home/lewisliu/RealSG/.local-secrets/kakou_api_key.txt`；更换key只需编辑该私有文件，内容仅保留一行密钥。若更换服务商，还需修改配置中的`base_url`、`model`及适用的`protocol`（`responses`或`chat_completions`），不要改算法文件。凭据优先级是：配置的环境变量→`api_key_file`→内联`api_key`；默认环境变量改为`REALSG_GPT_API_KEY`，未配置环境变量名且新变量为空时兼容旧`PARTAWARE_GPT_API_KEY`。无密钥示例在`codex/setup/gpt_vision.example.json`。不要把密钥写命令/报告/记录。本会话已授权原GPT接口费用。当前逐对象局部识图、可查询区域识别、名称校准/归约都是主流程；首轮全景GPT识图已移除。

提示词和名称policy/calibration统一在`scannet/script/realsg/config/`，主入口自动读取并记录SHA。每个build RGB需要有效响应；模型成功回答null是合法弃权，网络/协议失败不能冒充unknown后报成功。缓存核RGB/scene/frame/模型/参数/提示词指纹，不匹配停止。冻结阈值不在新场景临时重选。

## 查看与研究记录

建图自动在输出顶层写自然RGB、实例PLY、topology_map、`VISUALIZE.md`、`visualization_config.json`及`product.json`，无需另写代码、manifest或policy。唯一入口自动调用RealSG仓库已有的source、GPT识图、mask、MV3DIS、区域命名和导出模块。`construction/`只保存本扫描实际消费的数据和必要配置；程序文件/源码、模型权重、虚拟环境和密钥不进入场景成品，阶段记录仅保存worker路径/SHA及数据输入输出哈希。你只需运行同一条CLI命令，不需要额外写或下载代码。具体保留边界见主报告§4.0。`--show_rgb`只加左栏；仅显式`--enable_picking`开启picking。X11命令见[README](../README.md)。

测试：`PYTHONPATH=scannet/script /home/lewisliu/miniconda3/envs/scannet-sg/bin/python -m unittest discover -s scannet/script/tests_realsg`，在仓库根执行。

`tools/research_record.py`和`tools/record_research_run.py`供新实验封存；普通建图无需手写spec。采用路线、有效结果、必要对照与论文图表的追溯要求已并入主报告第8节。
