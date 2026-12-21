---
library_name: pytorch
tags:
  - hand-pose-estimation
  - egocentric
  - 3d-hand-reconstruction
  - arxiv:2611.30254
---

# Innata-0-Hand

Innata-0-Hand estimates camera-space joints, articulation, hand shape, placement and camera intrinsics from video.

The Innata team trained the reconstruction weights. The design follows the clean-latent encoding and bidirectional spatiotemporal decoder of ACE-Ego-Hand, using Wan2.2-Fun-5B-Control as the visual initialization described in the paper. This repository contains the merged model, video encoder and fixed conditioning tensor. [Innata-0 §10.1](https://arxiv.org/html/2611.30254v1#S10.SS1) · [ACE-Ego-Hand](https://arxiv.org/abs/2608.20308) · [Wan2.2-Fun-5B-Control](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control)

Pass this directory to `--weights-dir`. Download the two MANO models separately under their license. [MANO license](https://mano.is.tue.mpg.de/license.html)
