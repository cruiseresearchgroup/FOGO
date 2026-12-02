# FOGO: continual fine-tuning of LLaVA-1.5-7B on VQA v2

Continual VisualQA (10 reasoning-type tasks of VQA v2, CL-MoE benchmark) with LLaVA-1.5-7B and
MoE-LoRA, where only the optimizer changes (AdamW, Muon, FOGO). This folder is a fork of
[CL-MoE](https://github.com/ECNU-ICALK/CL-MoE), itself built on [LLaVA](https://github.com/haotian-liu/LLaVA).

FOGO for LLaVA is `CLMoE/peft/tuners/fogo_optimizer.py` (class `FOGOForHF`).
Installation, data, training and evaluation are described in the
[main README](../README.md#56-continual-fine-tuning-of-llava-15-7b-vqa-v2).
