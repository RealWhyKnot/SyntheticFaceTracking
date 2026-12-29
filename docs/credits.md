# Licenses and credits

Synthetic Face Tracking © 2026 WhyKnot. Both the code and the bundled speech model are licensed under the GNU General Public License, version 3 or later (see [LICENSE](../LICENSE)). The third-party libraries, datasets, and artwork below keep their own licenses.

## NAudio

The module includes NAudio.Core and NAudio.Wasapi 2.2.1. The separate recorder also uses NAudio. Copyright 2020 Mark Heath, package copyright 2023 Mark Heath. [MIT license](../licenses/NAudio.txt) · [NAudio 2.2.1](https://github.com/naudio/NAudio/tree/v2.2.1)

## BEAT

Training uses the English v0.2.1 audio, TextGrid phone timings, and facial blendshapes from [BEAT](https://github.com/PantoMatrix/BEAT), hosted at [haiyangliu0/BEAT](https://huggingface.co/datasets/haiyangliu0/BEAT) under the [Apache License 2.0](../licenses/Apache-2.0.txt). Our scripts resample the audio, align it to the frames, and map the blendshapes onto mouth channels. Only the model weights ship in the release; none of the audio or motion capture data is included.

Haiyang Liu, Zihao Zhu, Naoya Iwamoto, Yichen Peng, Zhengqing Li, You Zhou, Elif Bozkurt and Bo Zheng. [BEAT: A Large-Scale Semantic and Emotional Multi-Modal Dataset for Conversational Gestures Synthesis](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605.pdf), ECCV 2022.

## LibriSpeech

Offline distillation for the bundled speech model uses English speech audio from the `train-clean-100` subset of [LibriSpeech](https://www.openslr.org/12/) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. That audio is only used offline to generate training targets on extra voices and stays out of the repository and release packages.

Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. [Librispeech: An ASR corpus based on public domain audio books](https://ieeexplore.ieee.org/document/7178964), ICASSP 2015.

## WavLM and HuBERT

During offline distillation, teacher models extract speech features from Microsoft [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and Meta [HuBERT](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert) (both MIT licensed) through `torchaudio`. Neither the teacher weights nor those libraries ship with the module.

## VRCFaceTracking

[VRCFaceTracking](https://github.com/RealWhyKnot/VRCFaceTracking) provides the host and module API. Copyright 2024 benaclejames. The build uses a [pinned reference assembly](https://github.com/RealWhyKnot/VirtualDesktop.VRCFaceTracking/blob/aa336ce670515fac0a2109e27be5878bf345ec67/3rdParty/VRCFaceTracking.Core.dll), which is left to the host in the ZIP.

The icon and banners adapt the [VRCFaceTracking artwork](https://github.com/RealWhyKnot/VRCFaceTracking/tree/803d185e14f03a42a1436959555560612fddbd1d/.github/assets). The mechanical side is mirrored and recolored, with new typesetting and matching link colors. [Apache License 2.0](../licenses/Apache-2.0.txt)

## Virtual Desktop

The optional recorder uses the shared memory layout from [VirtualDesktop.VRCFaceTracking](https://github.com/guygodin/VirtualDesktop.VRCFaceTracking). Copyright 2023 guygodin. [MIT license](../licenses/VirtualDesktop.txt)
