"""Export GR-ConvNet grasp networks (Grasp-Anything ICRA 2024 weights, robotic-grasping Jacquard
weights) to ONNX for ``ddc.grasp_net``. Runs on a Linux host with PyTorch (never the MBA): see
``scripts/fetch_grasp_net_onnx.sh``. The checkpoints are whole pickled modules, so the directory of a
Grasp-Anything (or robotic-grasping) checkout must be on PYTHONPATH (``inference.models.grconvnet3``).

    PYTHONPATH=Grasp-Anything python export_grasp_net_onnx.py IN_CHECKPOINT OUT.onnx

Input ``x`` (1, C, 224, 224): C=3 RGB (/255 minus the image mean), 1 depth (metres minus the mean,
clipped to +-1) or 4 depth then RGB. Outputs ``q``, ``cos2``, ``sin2``, ``width`` (1, 1, 224, 224) raw.
"""

import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
net = torch.load(src, map_location="cpu", weights_only=False).eval()
c = net.conv1.in_channels
torch.onnx.export(net, torch.zeros(1, c, 224, 224), dst, opset_version=17,
                  input_names=["x"], output_names=["q", "cos2", "sin2", "width"])
print(dst, "channels", c)
