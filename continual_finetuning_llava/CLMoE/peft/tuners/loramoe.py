# -*- encoding: utf-8 -*-
import warnings
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.pytorch_utils import Conv1D
from typing import Optional, Tuple, List
from ..utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
    ModulesToSaveWrapper,
)
from .lora import (
    LoraConfig,
    LoraLayer,
    LoraModel,
    mark_only_lora_as_trainable,
    Linear8bitLt,
    Linear4bit,
    Embedding,
    Conv2d,
)

from ..import_utils import is_bnb_4bit_available, is_bnb_available
if is_bnb_available():
    import bitsandbytes as bnb

# ==========================================
# 1. Config Definition
# ==========================================
@dataclass
class CLMoEMOELoraConfig(LoraConfig):
    target_modules: Optional[List[str]] = field(default_factory=lambda: ["gate_proj", "up_proj", "down_proj"])
    expert_num: int = field(default=4)

    def __post_init__(self):
        self.peft_type = PeftType.MOE_LORA_CLMoE

# ==========================================
# 2. Components
# ==========================================

class LoRAMoERouter(nn.Module):
    def __init__(self, in_features: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.classifier = nn.Linear(in_features, num_experts, bias=False)
        self.register_buffer("router_aux_loss", torch.tensor(0.0))
        torch.nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)

    def compute_load_balancing_loss(self, router_logits: torch.Tensor, top_k: int = 2) -> torch.Tensor:
        if router_logits.dim() > 2:
            router_logits = router_logits.view(-1, self.num_experts)
        routing_probs = F.softmax(router_logits, dim=-1)
        density_1 = routing_probs.mean(dim=0)
        _, topk_indices = torch.topk(router_logits, k=top_k, dim=-1)
        mask = F.one_hot(topk_indices, num_classes=self.num_experts).view(-1, self.num_experts).float()
        density_2 = mask.mean(dim=0)
        return (density_1 * density_2).sum() * self.num_experts

    def forward(self, hidden_states: torch.Tensor) -> Tuple:
        input_dtype = hidden_states.dtype
        router_logits = self.classifier(hidden_states)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32).to(input_dtype)

        topk_weights, topk_indices = torch.topk(router_probs, k=2, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        if self.training:
            self.router_aux_loss = self.compute_load_balancing_loss(router_logits)
        else:
            self.router_aux_loss = self.router_aux_loss.zero_()

        return topk_indices, topk_weights, router_logits


class CLMoEMOEExpert(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.mlp = nn.Linear(self.in_features, self.out_features, bias=False)
        self.weight = self.mlp.weight

    def forward(self, x):
        return self.mlp(x)


class CLMoEMOELinearA(nn.Module):
    '''MMOE based LoRA A block'''
    def __init__(self, in_features, out_features, expert_num) -> None:
        super().__init__()
        self.expert_num = expert_num
        self.in_features, self.out_features = in_features, out_features
        self.loraA = nn.ModuleList([])
        assert self.out_features % self.expert_num == 0
        self.r = self.out_features // self.expert_num
        for _ in range(self.expert_num):
            self.loraA.append(CLMoEMOEExpert(self.in_features, self.r))

    def forward(self, x):
        return [self.loraA[i](x) for i in range(self.expert_num)]


class CLMoEMOELinearB(nn.Module):
    '''MMOE based LoRA B block'''
    def __init__(self, in_features, out_features, expert_num) -> None:
        super().__init__()
        self.expert_num = expert_num
        self.in_features, self.out_features = in_features, out_features
        self.loraB = nn.ModuleList([])
        assert self.in_features % self.expert_num == 0
        self.r = self.in_features // self.expert_num
        for _ in range(self.expert_num):
            self.loraB.append(CLMoEMOEExpert(self.r, self.out_features))

    def forward(self, x):
        return [self.loraB[i](x[i]) for i in range(self.expert_num)]

# ==========================================
# 3. Layers & Model
# ==========================================

class CLMoEMOELoraLayer(LoraLayer):
    def __init__(self, in_features: int, out_features: int, expert_num: int):
        super().__init__(in_features, out_features)
        self.expert_num = expert_num

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        lora_dropout_layer = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_dropout.update(nn.ModuleDict({adapter_name: lora_dropout_layer}))
        if r > 0:
            self.lora_A.update(nn.ModuleDict({adapter_name: CLMoEMOELinearA(self.in_features, r, self.expert_num)}))
            self.lora_B.update(nn.ModuleDict({adapter_name: CLMoEMOELinearB(r, self.out_features, self.expert_num)}))
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)

    def reset_lora_parameters(self, adapter_name):
        if adapter_name in self.lora_A.keys():
            for i in range(self.expert_num):
                nn.init.normal_(self.lora_A[adapter_name].loraA[i].mlp.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.lora_B[adapter_name].loraB[i].mlp.weight)


class CLMoEMOELoraLinear(nn.Linear, CLMoEMOELoraLayer):
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        **kwargs,
    ):
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        self.expert_num = kwargs.pop("expert_num", 4)
        self.topk = 2

        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        CLMoEMOELoraLayer.__init__(self, in_features=in_features,
                                   out_features=out_features,
                                   expert_num=self.expert_num)

        self.lora_router = nn.ModuleDict({
            adapter_name: LoRAMoERouter(in_features, self.expert_num)
        })

        self.weight.requires_grad = False
        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.active_adapter = adapter_name

    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        if self.active_adapter not in self.lora_A.keys():
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        if self.disable_adapters:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r[self.active_adapter] > 0:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            x = x.to(self.lora_A[self.active_adapter].loraA[0].mlp.weight.dtype)

            topk_indices, topk_weights, _ = self.lora_router[self.active_adapter](x)

            for i in range(self.expert_num):
                mask = (topk_indices == i)
                expert_routing_weight = (topk_weights * mask.float()).sum(dim=-1, keepdim=True)
                expert_out = self.lora_B[self.active_adapter].loraB[i](
                    self.lora_A[self.active_adapter].loraA[i](
                        self.lora_dropout[self.active_adapter](x)
                    )
                )
                result += expert_out * self.scaling[self.active_adapter] * expert_routing_weight
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        return result.to(previous_dtype)
    def get_representation(self, module_or_adapter, expert_idx_or_data, data=None):
        """
        统一获取表示的辅助函数。
        """
        with torch.no_grad():
            adapter_name = module_or_adapter
            expert_idx = expert_idx_or_data
            # 模拟 Expert Forward: A -> Dropout -> B
            lora_a = self.lora_A[adapter_name].loraA[expert_idx]
            lora_b = self.lora_B[adapter_name].loraB[expert_idx]
            return lora_b(lora_a(data))

# ==========================================
# 4. Model Wrapper
# ==========================================

class CLMoEMOELoraModel(LoraModel):
    def __init__(self, model, config, adapter_name):
        nn.Module.__init__(self)
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_clitmoelora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError(
                "MMOELoraModel supports only 1 adapter with bias. When using multiple adapters, set bias to 'none' for all adapters."
            )
        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)

    def _find_and_replace(self, adapter_name):
        lora_config = self.peft_config[adapter_name]
        self._check_quantization_dependency()
        is_target_modules_in_base_model = False
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if not self._check_target_module_exists(lora_config, key):
                continue
            is_target_modules_in_base_model = True
            parent, target, target_name = _get_submodules(self.model, key)

            if isinstance(target, LoraLayer) and isinstance(target, torch.nn.Conv2d):
                target.update_layer_conv2d(adapter_name, lora_config.r, lora_config.lora_alpha,
                                           lora_config.lora_dropout, lora_config.init_lora_weights)
            elif isinstance(target, LoraLayer) and isinstance(target, torch.nn.Embedding):
                target.update_layer_embedding(adapter_name, lora_config.r, lora_config.lora_alpha,
                                              lora_config.lora_dropout, lora_config.init_lora_weights)
            elif isinstance(target, LoraLayer):
                target.update_layer(adapter_name, lora_config.r, lora_config.lora_alpha,
                                    lora_config.lora_dropout, lora_config.init_lora_weights)
            else:
                new_module = self._create_new_module(lora_config, adapter_name, target)
                self._replace_module(parent, target_name, new_module, target)

        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {lora_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _create_new_module(self, lora_config, adapter_name, target):
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "expert_num": lora_config.expert_num,
        }
        loaded_in_4bit = getattr(self.model, "is_loaded_in_4bit", False)
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)

        if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update({
                "has_fp16_weights": target.state.has_fp16_weights,
                "memory_efficient_backward": target.state.memory_efficient_backward,
                "threshold": target.state.threshold,
                "index": target.index,
            })
            new_module = Linear8bitLt(adapter_name, target.in_features, target.out_features,
                                      bias=bias, **eightbit_kwargs)
        elif loaded_in_4bit and is_bnb_4bit_available() and isinstance(target, bnb.nn.Linear4bit):
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update({
                "compute_dtype": target.compute_dtype,
                "compress_statistics": target.weight.compress_statistics,
                "quant_type": target.weight.quant_type,
            })
            new_module = Linear4bit(adapter_name, target.in_features, target.out_features,
                                    bias=bias, **fourbit_kwargs)
        elif isinstance(target, torch.nn.Embedding):
            embedding_kwargs = kwargs.copy()
            embedding_kwargs.pop("fan_in_fan_out", None)
            in_features, out_features = target.num_embeddings, target.embedding_dim
            new_module = Embedding(adapter_name, in_features, out_features, **embedding_kwargs)
        elif isinstance(target, torch.nn.Conv2d):
            out_channels, in_channels = target.weight.size()[:2]
            kernel_size = target.weight.size()[2:]
            new_module = Conv2d(adapter_name, in_channels, out_channels, kernel_size,
                                target.stride, target.padding, **kwargs)
        else:
            if isinstance(target, torch.nn.Linear):
                in_features, out_features = target.in_features, target.out_features
                if kwargs["fan_in_fan_out"]:
                    warnings.warn(
                        "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                        "Setting fan_in_fan_out to False."
                    )
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
            elif isinstance(target, Conv1D):
                in_features, out_features = (
                    target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                )
                kwargs["is_target_conv_1d_layer"] = True
                if not kwargs["fan_in_fan_out"]:
                    warnings.warn(
                        "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                        "Setting fan_in_fan_out to True."
                    )
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
            else:
                raise ValueError(
                    f"Target module {target} is not supported. "
                    f"Currently, only `torch.nn.Linear` and `Conv1D` are supported."
                )
            new_module = CLMoEMOELoraLinear(adapter_name, in_features, out_features,
                                            bias=bias, **kwargs)
        return new_module

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    @staticmethod
    def _prepare_clitmoelora_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[
                model_config["model_type"]
            ]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def _unload_and_optionally_merge(self, merge=True):
        if getattr(self.model, "is_loaded_in_8bit", False) or getattr(self.model, "is_loaded_in_4bit", False):
            raise ValueError("Cannot merge LORA layers when the model is loaded in 8-bit mode")

        key_list = [key for key, _ in self.model.named_modules() if "lora" not in key]
        for key in key_list:
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
            if isinstance(target, LoraLayer):
                if isinstance(target, nn.Embedding):
                    new_module = torch.nn.Embedding(target.in_features, target.out_features)
                elif isinstance(target, nn.Conv2d):
                    new_module = torch.nn.Conv2d(
                        target.in_channels, target.out_channels,
                        kernel_size=target.kernel_size, stride=target.stride,
                        padding=target.padding, dilation=target.dilation,
                    )
                else:
                    bias = target.bias is not None
                    if getattr(target, "is_target_conv_1d_layer", False):
                        new_module = Conv1D(target.out_features, target.in_features)
                    else:
                        new_module = torch.nn.Linear(target.in_features, target.out_features, bias=bias)

            if isinstance(target, ModulesToSaveWrapper):
                setattr(parent, target_name, target.modules_to_save[target.active_adapter])

        return self.model
