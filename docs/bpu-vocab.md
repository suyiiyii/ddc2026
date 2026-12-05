# 工具词表版 YOLOE（S100P BPU）

S100P 预装的 `yoloe_11s_seg_pf_nashe_640x640_nv12.hbm` 是 prompt-free 版，4585 类通用词表，工位上的东西常叫错（标定板→`musical keyboard`，二维码→`license`）。这里把 Ultralytics `yoloe-11s-seg.pt`（文本提示版）用 `set_classes` 固化成我们的工具词表（`scripts/bpu/tool_vocab.tsv`，65 类），导出 ONNX，再用地瓜 OpenExplorer 3.7.0 编译成 S100P（nash-m）的 `.hbm`。输入和预装模型一样是 640×640 NV12，10 个输出的顺序也一样，`src/ddc/yoloe.py` 的 `YoloeDetector(model_path, labels_path)` 换两个路径就能用，不用改代码。

## 工具链

- OE 3.7.0 对应板上系统 4.0.5（`cat /etc/version` 是 `4.0.5-Beta`）。不用注册：`oe-package-3.7.0-s100-s600.tgz` 2.85 GB 公开下载；CPU docker 镜像 11.2 GB（registry 账号是文档里公开的只读账号）。
- 没用 docker：OE 包里的 `package/host/ai_toolchain/*.whl` 直接装进 Python 3.10 venv 就有 `hb_compile`（dev54 是 Ubuntu 24.04，系统 Python 3.12，用 uv 装 3.10）。省 11 GB 下载和磁盘。
- 文档：<https://developer.d-robotics.cc/rdk_s_doc/Advanced_development/toolchain_development/algorithm_toolchain>；Model Zoo 转换说明 `rdk_model_zoo` main 分支 `samples/vision/yoloe/conversion/README_cn.md`（只支持 prompt-free，头部写法参考了它的 `export_heads.py`）。

## 复现（dev54，`/root/dev/ddc-bpu-vocab/`）

```bash
cd /root/dev/ddc-bpu-vocab        # scripts/ = 本仓库 scripts/bpu/，src/ = 本仓库 src/，imgs/ = 实拍图
# 1. 工具链：OE 包 → Python 3.10 venv（约 10 分钟，主要是下载）
curl -o dl/oe-package-3.7.0-s100-s600.tgz https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe/3.7.0/oe-package-3.7.0-s100-s600.tgz
P=./drobotics_s100_s600_open_explorer_v3.7.0/package/host/ai_toolchain
(cd dl && tar xzf oe-package-3.7.0-s100-s600.tgz $P/requirements.txt $P/hbdk4_compiler-4.7.5-cp310-cp310-manylinux_2_17_x86_64.whl \
  $P/hbdk4_runtime_x86_64_unknown_linux_gnu_nash-4.7.5-py3-none-any.whl $P/hbdk4_march-4.7.5-cp310-abi3-manylinux_2_17_x86_64.whl \
  $P/hmct-2.6.5-cp310-cp310-linux_x86_64.whl $P/horizon_tc_ui-3.5.3-py3-none-linux_x86_64.whl)
python3 -m venv venv-export && venv-export/bin/pip install uv
venv-export/bin/uv python install 3.10 && venv-export/bin/uv venv -p 3.10 venv-oe
W=dl/$P; grep -v pycocotools $W/requirements.txt > oe-req.txt   # pycocotools 2.0.3 编不过，编译用不到
venv-export/bin/uv pip install -p venv-oe/bin/python -r oe-req.txt $W/*.whl torch==2.6.0+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# 2. 导出 ONNX（权重和 MobileCLIP 文本编码器 572 MB 自动下载到 work/）
venv-export/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
venv-export/bin/uv pip install -p venv-export/bin/python ultralytics onnx onnxruntime onnxslim scipy
mkdir -p work && cd work
nice -n 15 ../venv-export/bin/python ../scripts/export_vocab_onnx.py --vocab ../scripts/tool_vocab.tsv --out export
# 3. 校准数据（6 张实拍 + 2 张工具台裁图，各加镜像和中心裁剪 = 24 个 npy）+ 编译
../venv-oe/bin/python ../scripts/prep_calib.py ../imgs calib
cp ../scripts/config_nashm.yaml .
systemd-run --scope -p MemoryMax=8G nice -n 15 env PATH=$PWD/../venv-oe/bin:$PATH hb_compile -c config_nashm.yaml
# 4. 主机浮点基线（同一份前后处理，ONNX 跑在 CPU 上）
PYTHONPATH=../src ../venv-export/bin/python ../scripts/compare.py --model export/yoloe_11s_seg_tools65.onnx --names export/yoloe_11s_seg_tools65.names ../imgs/*
```

拷到板子、单帧对比（不碰任何服务，每张图一次预热外只推理一次）：

```bash
scp work/bpu_nashm/yoloe_11s_seg_tools65_nashm_640x640_nv12.hbm work/export/yoloe_11s_seg_tools65.names ddc-s100p:/root/ddc-wt/bpu-vocab/model/
ssh ddc-s100p 'cd /root/ddc-wt/bpu-vocab && PYTHONPATH=src python3 compare.py --model model/yoloe_11s_seg_tools65_nashm_640x640_nv12.hbm --names model/yoloe_11s_seg_tools65.names imgs/*'
```

在应用里用：`YoloeDetector("/root/ddc-wt/bpu-vocab/model/yoloe_11s_seg_tools65_nashm_640x640_nv12.hbm", "/root/ddc-wt/bpu-vocab/model/yoloe_11s_seg_tools65.names")`。

## 结果

2026-12-05/06 实测，阈值 0.25，类别无关 NMS 0.6。板上是 S100P（手掌跟随同时在跑，负载约 10），每张图单次推理，耗时含 `yoloe.py` 的前后处理。

| 图 | 预装 prompt-free（BPU，nash-e） | 工具词表 65 类，浮点 ONNX（dev54 CPU） | 工具词表 65 类，BPU（nash-m） |
|---|---|---|---|
| 腕部 162632（标定板、剪刀、电脑） | 18 个 / 50 ms：musical keyboard、laptop、pencil、license、computer chair、embellishment… | 7 个：laptop、keyboard（标定板）、pen（剪刀）、sticky notes、cup、book | 7 个 / 9.4 ms：pencil 0.64（剪刀）、keyboard（标定板）、laptop×2、cup、book、sticky notes |
| 腕部 162241 | 14 个 / 48 ms：person、musical keyboard、computer chair、office desk、pencil… | 5 个：keyboard、pencil、sticky notes、headphones、cup | 7 个 / 10.5 ms：keyboard、pencil、cup×2、sticky notes、headphones、monitor |
| 腕部 162207 | 6 个 / 52 ms：keyboard、computer desk、passbook、researcher、pen、license | 3 个：keyboard、pen、usb cable | 4 个 / 11.0 ms：keyboard、pen、book、mouse |
| 工具台裁图 a（钳子、胶带、焊锡） | 10 个 / 52 ms：paperback book、toy car×3、showcase、scissors、musical keyboard、crayon… | 5 个：tape roll 0.73、book、storage box、robot gripper×2（黄柄钳子） | 5 个 / 10.8 ms：tape roll×2、scissors 0.50（黄柄尖嘴钳）、calibration board 0.41（洞洞板）、solder wire spool 0.33 |
| 工具台裁图 b | 21 个 / 52 ms：passbook、workbench、insulated cup×2、toy car×2、pen、crayon… | 10 个：tape roll×4、storage box、pen×2、book、needle-nose pliers 0.39、paper | 14 个 / 12.4 ms：tape roll×4、scissors 0.63、book、storage box、pen×2、paper、glue stick、soldering iron… |
| 会场桌面 335 | 8 个 / 55 ms：office chair×2、office desk、passbook、chair、laptop… | 2 个：laptop、book | 3 个 / 10.9 ms：laptop×2、book |
| 顶视 frame | 5 个 / 48 ms：martial arts gym、person、traffic sign×2、summer evening | 0 个 | 0 个 / 5.9 ms |

产物（模型不进 git）：

| 文件 | sha256 | 位置 |
|---|---|---|
| `yoloe_11s_seg_tools65_nashm_640x640_nv12.hbm`（18.3 MB） | `de17a35b61e313f5274ea9314cbc066d41ae4c7585b2f85a1e2f66d213440d46` | dev54 `/root/dev/ddc-bpu-vocab/work/bpu_nashm/`；板上 `/root/ddc-wt/bpu-vocab/model/` |
| `yoloe_11s_seg_tools65.names` | `e250b8a01d873a42465f48c78e6251c16cdb59f2a8024a2191a5f305fb7ec783` | dev54 `work/export/`；板上同上 |
| `yoloe_11s_seg_tools65.onnx`（浮点） | `56a6d7ed32a0355ab2db9f9db260159db4b76fc8d89d5b9960a254eff09524be` | dev54 `work/export/` |

- nash-m 模型能在这台 S100P 上直接跑（`hbm_runtime` 加载 0.12 s）。10 个输出都是 FLOAT32，`output_quants` 的 scale 为空，`yoloe.py` 走不反量化的分支。
- 每帧 6–12 ms（含前后处理），预装模型 48–55 ms：类别从 4585 降到 65，后处理快很多；hb_compile 估的 BPU 纯推理 1.67 ms。
- 编译耗时：校准 5.5 分钟 + 编译 15 分钟（O2，jobs 8，nice 15），峰值内存约 3.5 GB。

浮点版和 BPU 版的观察：

- 名字都来自我们的词表，不再出现 `toy car`、`passbook`、`summer evening` 这类离谱词；胶带卷稳定叫对（BPU 0.55–0.75），焊锡丝、电烙铁偶尔叫对；尖嘴钳只有浮点版在一张图里叫对（0.39）。
- 但 YOLOE-11s 文本提示会认错近义物：标定板两版都叫 `keyboard`（词表里的 `calibration board` 反而被安到洞洞板上），张开的剪刀叫 `pen`/`pencil`，黄柄尖嘴钳浮点叫 `robot gripper`、BPU 叫 `scissors`。量化后名字有变动、检出数略多，但没有变成离谱词。
- 结论：工具词表版适合当快层（快 5 倍、名字至少是工位物品），名字还不能直接信；要靠它出名字得调词表（删易混类、换说法、多写同义提示）再重编，或继续让慢层大模型起名。
- 测试图也在校准集里（实拍图太少），表里的数偏乐观。
- 量化余弦相似度（hb_compile 报告，24 张校准图）：cls 0.990–0.992，box 0.936–0.948，mask 系数 0.889–0.954，protos 0.901。

## 坑

- `export_vocab_onnx.py`：`set_classes` 之后 `model.fuse()` 不会把文本嵌入融进头里，要像 Ultralytics exporter 那样再调 `head.fuse(model.pe)`；脚本用未融合的文本对比头做参照，全部 anchor 的分数、框、掩码系数误差 < 1e-3 才导出。
- dev54（EPYC 7302 + VMware）上 torch 2.15 的 oneDNN `ConvTranspose2d` 直接 SIGFPE（`trap divide error ... libtorch_cpu.so`），脚本里关了 `torch.backends.mkldnn`。
- 校准时 ORT 报 `/model.10/m/m.0/attn/Reshape` 形状错再自动退回 batch 1，是 C2PSA 的 reshape 写死了 batch，不影响结果。
- Model Zoo 的 `prepare.py` 明确拒绝 S100P + YOLOE-11 组合、`export.py` 只认 prompt-free 头，所以没直接用，只参考了输出布局和 YAML。
