# Licenses and credits

Synthetic Face Tracking © 2026 WhyKnot. The original code and the bundled speech model are available under the GNU General Public License, version 3 or later. See [LICENSE](../LICENSE). The following works retain their own terms.

## NAudio

The module embeds NAudio.Core and NAudio.Wasapi 2.2.1. The separate recorder also uses NAudio. Copyright 2020 Mark Heath, package copyright 2023 Mark Heath. [MIT license](../licenses/NAudio.txt) · [NAudio 2.2.1](https://github.com/naudio/NAudio/tree/v2.2.1)

## BEAT

The included model uses the English v0.2.1 speech and facial blendshapes from [BEAT](https://github.com/PantoMatrix/BEAT), distributed through [haiyangliu0/BEAT](https://huggingface.co/datasets/haiyangliu0/BEAT) under the [Apache License 2.0](../licenses/Apache-2.0.txt). The training tools resample and align the recordings and map the original blendshapes to mouth channels. The model contains learned weights. The recordings and motion files stay out of the package.

Haiyang Liu, Zihao Zhu, Naoya Iwamoto, Yichen Peng, Zhengqing Li, You Zhou, Elif Bozkurt and Bo Zheng. [BEAT: A Large-Scale Semantic and Emotional Multi-Modal Dataset for Conversational Gestures Synthesis](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605.pdf), ECCV 2022.

## VRCFaceTracking

[VRCFaceTracking](https://github.com/RealWhyKnot/VRCFaceTracking) provides the host and module API. Copyright 2024 benaclejames. The build uses a [pinned reference assembly](https://github.com/RealWhyKnot/VirtualDesktop.VRCFaceTracking/blob/aa336ce670515fac0a2109e27be5878bf345ec67/3rdParty/VRCFaceTracking.Core.dll). The ZIP leaves that assembly to the host.

The icon and banners adapt the [VRCFaceTracking artwork](https://github.com/RealWhyKnot/VRCFaceTracking/tree/803d185e14f03a42a1436959555560612fddbd1d/.github/assets). The mechanical half of the face is mirrored and recolored, with new typesetting and matching link colors. [Apache License 2.0](../licenses/Apache-2.0.txt)

## Virtual Desktop

The optional recorder uses the shared memory layout from [VirtualDesktop.VRCFaceTracking](https://github.com/guygodin/VirtualDesktop.VRCFaceTracking). Copyright 2023 guygodin. [MIT license](../licenses/VirtualDesktop.txt)
