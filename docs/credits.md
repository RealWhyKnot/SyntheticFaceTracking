# Licenses and credits

Synthetic Face Tracking © 2026 WhyKnot. The source code and the provided model weights are licensed under the GNU General Public License version 3 or later ([LICENSE](../LICENSE)). Training datasets and teacher networks are only used offline and are not part of the releases. The third-party libraries, datasets and artwork used are licensed as listed below.

## Bundled libraries and integrations

The module includes NAudio.Core and NAudio.Wasapi 3.4.0. The separate recorder also uses NAudio 3.4.0. Copyright 2020 Mark Heath, package copyright 2023 Mark Heath. [MIT license](../licenses/NAudio.txt) · [NAudio](https://github.com/naudio/NAudio)

[VRCFaceTracking](https://github.com/RealWhyKnot/VRCFaceTracking) provides the host and module API. Copyright 2024 benaclejames. The build uses a [pinned reference assembly](https://github.com/RealWhyKnot/VirtualDesktop.VRCFaceTracking/blob/aa336ce670515fac0a2109e27be5878bf345ec67/3rdParty/VRCFaceTracking.Core.dll), which is left to the host in the ZIP.

The icon and banners adapt the [VRCFaceTracking artwork](https://github.com/RealWhyKnot/VRCFaceTracking/tree/803d185e14f03a42a1436959555560612fddbd1d/.github/assets). The mechanical side is mirrored and recolored, with new typesetting and matching link colors. [Apache License 2.0](../licenses/Apache-2.0.txt)

When SteamVR is already open, the eye module dynamically loads `openvr_api.dll` from your SteamVR install to read headset rotation and controller positions. OpenVR isn't bundled here and the module won't start SteamVR.

The optional recorder uses the shared memory layout from [VirtualDesktop.VRCFaceTracking](https://github.com/guygodin/VirtualDesktop.VRCFaceTracking). Copyright 2023 guygodin. [MIT license](../licenses/VirtualDesktop.txt)

## Speech and emotion training data

Audio, TextGrid phone alignments, and facial blendshapes come from English [BEAT](https://github.com/PantoMatrix/BEAT) v0.2.1 on [haiyangliu0/BEAT](https://huggingface.co/datasets/haiyangliu0/BEAT) ([Apache License 2.0](../licenses/Apache-2.0.txt)). Haiyang Liu, Zihao Zhu, Naoya Iwamoto, Yichen Peng, Zhengqing Li, You Zhou, Elif Bozkurt and Bo Zheng, [BEAT: A Large-Scale Semantic and Emotional Multi-Modal Dataset for Conversational Gestures Synthesis](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605.pdf), ECCV 2022.

Offline distillation for the speech model uses English speech audio from `train-clean-100` in [LibriSpeech](https://www.openslr.org/12/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) alongside teacher feature extraction from Microsoft [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and Meta [HuBERT](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert) (MIT license) via `torchaudio`. Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, [Librispeech: An ASR corpus based on public domain audio books](https://ieeexplore.ieee.org/document/7178964), ICASSP 2015.

For `voice_emotion.sftm`, we also use conversational English audio from [MELD](https://github.com/declare-lab/MELD) hosted at [ajyy/MELD_audio](https://huggingface.co/datasets/ajyy/MELD_audio) under GPL-3.0. Soujanya Poria, Devamanyu Hazarika, Navonil Majumder, Gautam Naik, Erik Cambria, and Rada Mihalcea, [MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations](https://aclanthology.org/P19-1050/), ACL 2019.

Multi-speaker emotional speech for `voice_emotion.sftm` also comes from [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) under ODbL-1.0 and DbCL-1.0. Houwei Cao, David G. Cooper, Michael K. Keutmann, Ruben C. Gur, Ani Nenkova, and Ragini Verma, *CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset*, IEEE Transactions on Affective Computing, 2014.

## Eye face detection datasets

Training for the 128 × 72 eye face detector (`eye_face.sfed`) uses four open-licensed image sets offline. None of the images are shipped in this repository or its releases:

- [deepghs/anime_face_detection](https://huggingface.co/datasets/deepghs/anime_face_detection) (MIT / CC BY 4.0) and [deepghs/anime_head_detection](https://huggingface.co/datasets/deepghs/anime_head_detection) (MIT / CC BY 4.0) for stylized avatar faces and heads.
- [HuangYiYang/Face-Mask-Detection-Dataset](https://huggingface.co/datasets/HuangYiYang/Face-Mask-Detection-Dataset) (MIT) for human faces with and without masks.
- [ADE20K](https://huggingface.co/datasets/dankyr/ade20k) ([Apache License 2.0](../licenses/Apache-2.0.txt)), filtered down to empty rooms and outdoor scenes with no people in them as negative examples. Bolei Zhou, Hang Zhao, Xavier Puig, Sanja Fidler, Adela Barriuso, and Antonio Torralba, *Scene Parsing through ADE20K Dataset*, CVPR 2017.
