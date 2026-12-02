import os
import torch
import torch.nn as nn

from torch.utils.data import Sampler

from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    has_length,
    ALL_LAYERNORM_LAYERS,
    ShardedDDPOption,
    logger,
)
from typing import List, Optional

from CLMoE.peft.tuners.fogo_optimizer import FOGOForHF
from CLMoE.peft.tuners.muon_optimizer import MuonForHF
from fogo_wandb_callback import FOGOWandbCallback, FOGOTaskTransitionCallback

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, 'no ignore status')
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return


def split_to_even_chunks(indices, lengths, num_chunks):
    """
    Split a list of indices into `chunks` chunks of roughly equal lengths.
    """

    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks

    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        # all samples are in the same modality
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)]
    lang_shuffle = [lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    megabatches = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]

    return [i for megabatch in megabatches for batch in megabatch for i in batch]


class LengthGroupedSampler(Sampler):
    r"""
    Sampler that samples indices in a way that groups together features of the dataset of roughly the same length while
    keeping a bit of randomness.
    """

    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        else:
            indices = get_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        return iter(indices)


class LLaVATrainer(Trainer):

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        if self.args.group_by_modality_length:
            lengths = self.train_dataset.modality_lengths
            return LengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
            )
        else:
            return super()._get_train_sampler()

    # =========================================================================
    def training_step(self, model, inputs):
        """
        执行一步训练。在这里插入自定义的梯度累积逻辑。
        """
        model.train()
        inputs = self._prepare_inputs(inputs)

        # 1. 标准的前向传播和反向传播 (计算 loss 和 gradients)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss = loss.mean()  # 多 GPU 时取平均

        # 反向传播
        if self.use_apex:
            from apex import amp
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            self.accelerator.backward(loss)

        # 2. [新增] 触发 Transient Expert 的梯度累积 (SI 算法核心)
        # 这必须发生在 backward() 之后，optimizer.step() 之前！
        # 兼容不同的模型包装方式 (DDP, DeepSpeed, PeftModel 等)
        if hasattr(model, "accumulate_te_grad"):
            model.accumulate_te_grad("default")
        elif hasattr(model, "module") and hasattr(model.module, "accumulate_te_grad"):
            model.module.accumulate_te_grad("default")
        elif hasattr(model, "base_model") and hasattr(model.base_model, "accumulate_te_grad"):
            model.base_model.accumulate_te_grad("default")

        return loss.detach() / self.args.gradient_accumulation_steps

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        带梯度检测的 compute_loss
        """
        # ... (前面的 inputs 处理和 label smoothing 保持不变) ...
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        
        outputs = model(**inputs)
        
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            loss = self.label_smoother(outputs, labels)
        else:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        # --- MoE 正则化 Loss ---
        # 1. 显式初始化为 Tensor，避免 float 类型转换的隐患
        # moe_reg_loss = torch.tensor(0.0, device=loss.device)
        moe_aux_loss = torch.tensor(0.0, device=loss.device)
        # moe_entropy_loss = torch.tensor(0.0, device=loss.device)
        for name, module in model.named_modules():
            # if hasattr(module, "get_regularization_loss"):
            #     reg_term = module.get_regularization_loss()
            #     moe_reg_loss = moe_reg_loss + reg_term # 使用显式加法
            if hasattr(module, "router_aux_loss"):
                # 累加 aux loss
                aux_loss_term = module.router_aux_loss
                moe_aux_loss = moe_aux_loss + aux_loss_term
        #这里每个loss都是3*32的累加值
        moe_aux_loss = moe_aux_loss /96
        total_loss = loss + 0.1 * moe_aux_loss

        
        return (total_loss, outputs) if return_outputs else total_loss

    def _get_fogo_optimizer(self):
        fogo = getattr(self, "_fogo_optimizer", None)
        if fogo is not None:
            return fogo
        opt = self.optimizer
        for _ in range(4):
            if isinstance(opt, FOGOForHF):
                return opt
            opt = getattr(opt, "optimizer", None)
            if opt is None:
                break
        return None

    def train(self, *args, **kwargs):
        fogo = self._get_fogo_optimizer()
        if fogo is not None:
            new_task = fogo._task_counter + 1
            fogo.set_task(new_task)
            fogo.begin_task_snapshot()
            logger.info("[FOGOForHF] Task %d snapshot taken (drift-aware freeze enabled).",
                        new_task)
        result = super().train(*args, **kwargs)
        fogo = self._get_fogo_optimizer()
        if fogo is not None:
            save_path = os.path.join(self.args.output_dir, "fogo_codebooks.pt")
            fogo.freeze_task_centroids()
            fogo.save_codebooks(save_path)
            logger.info("[FOGOForHF] Codebooks frozen and saved to %s", save_path)
        return result

    def create_optimizer(self):
        """
        Setup the optimizer.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        if self.sharded_ddp == ShardedDDPOption.SIMPLE:
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            if self.sharded_ddp == ShardedDDPOption.SIMPLE:
                self.optimizer = OSS(
                    params=optimizer_grouped_parameters,
                    optim=optimizer_cls,
                    **optimizer_kwargs,
                )
            elif os.environ.get("USE_MUON_OPTIMIZER", "0") == "1":
                self.optimizer = MuonForHF(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate,
                    weight_decay=self.args.weight_decay,
                )
                logger.info("[Muon] %s", self.optimizer)
            elif os.environ.get("USE_FOGO_OPTIMIZER", "1") == "0":
                # Baseline mode: standard AdamW for comparison
                self.optimizer = optimizer_cls(
                    optimizer_grouped_parameters,
                    **optimizer_kwargs,
                )
                logger.info("[Baseline] Using standard %s optimizer.", optimizer_cls.__name__)
            else:
                # FOGOForHF handles routing internally:
                #   min(m,n) >= min_fogo_dim  → FOGO pipeline
                #   everything else           → internal AdamW fallback
                fogo_kwargs = dict(
                    lr=self.args.learning_rate,
                    weight_decay=self.args.weight_decay,
                    min_fogo_dim=4,
                )
                for env_key, kw_key in (
                    ("FOGO_XI",           "xi"),
                    ("FOGO_GAMMA_HI",     "gamma_hi"),
                    ("FOGO_GAMMA_ST_MIN", "gamma_st_min"),
                    ("FOGO_GAMMA_ST_MAX", "gamma_st_max"),
                    ("FOGO_LAMBDA_PROX",  "lambda_prox"),
                    ("FOGO_SIGMA",        "sigma"),
                ):
                    val = os.environ.get(env_key)
                    if val is not None:
                        fogo_kwargs[kw_key] = float(val)
                self.optimizer = FOGOForHF(
                    optimizer_grouped_parameters,
                    **fogo_kwargs,
                )
                self.optimizer.register_param_tags(opt_model)
                load_path = getattr(self.args, "fogo_codebook_path", None)
                if load_path and os.path.exists(load_path):
                    self.optimizer.load_codebooks(load_path)
                self._fogo_optimizer = self.optimizer
                logger.info("[FOGOForHF] Optimizer created and tags registered.")

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)

            # Only save Adapter
            keys_to_match = ['mm_projector', 'vision_resampler']
            if getattr(self.args, "use_im_start_end", False):
                keys_to_match.extend(['embed_tokens', 'embed_in'])

            weight_to_save = get_mm_adapter_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)

            if self.args.local_rank == 0 or self.args.local_rank == -1:
                self.model.config.save_pretrained(output_dir)
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        else:
            super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            pass
        else:
            super(LLaVATrainer, self)._save(output_dir, state_dict)

def recursive_call_moe_hook(module: torch.nn.Module, method_name: str, adapter_name: str):
    """
    递归遍历模型的所有子模块，并调用指定方法。
    """
    called_count = 0
    
    # 检查当前模块是否是我们需要的MoE层
    if isinstance(module, CLMoEMOELoraLinear):
        if hasattr(module, method_name):
            # 找到目标方法，执行
            getattr(module, method_name)(adapter_name)
            return 1 # 返回1，表示找到了
    
    # 递归查找子模块
    for child in module.children():
        called_count += recursive_call_moe_hook(child, method_name, adapter_name)
        
    return called_count