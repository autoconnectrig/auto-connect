import time
from pathlib import Path
from functools import partial
from contextlib import nullcontext, contextmanager

import torch
from torch.nn import Module
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import _LRScheduler

from pytorch_custom_utils import (
    get_adam_optimizer,
    OptimizerWithWarmupSchedule,
    add_wandb_tracker_contextmanager
)

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

from beartype import beartype
from beartype.door import is_bearable
from beartype.typing import Optional, Tuple, Type, List


from utils import custom_collate, opt_collate_fn

# constants

DEFAULT_DDP_KWARGS = DistributedDataParallelKwargs(
    find_unused_parameters = True
)

# helper functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def cycle(dl):
    while True:
        for data in dl:
            yield data

def maybe_del(d: dict, *keys):
    for key in keys:
        if key not in d:
            continue

        del d[key]


# mesh transformer trainer
@add_wandb_tracker_contextmanager()
class RLMeshTransformerTrainer(Module):
    @beartype
    def __init__(
        self,
        model,
        reference_model,
        dataset: Dataset,
        num_train_steps: int,
        batch_size: int,
        grad_accum_every: int,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.,
        max_grad_norm: Optional[float] = 0.5,
        val_dataset: Optional[Dataset] = None,
        val_every = 1,
        val_num_batches = 5,
        scheduler: Optional[Type[_LRScheduler]] = None,
        scheduler_kwargs: dict = dict(),
        ema_kwargs: dict = dict(),
        exp_name: str = '',
        accelerator_kwargs: dict = dict(),
        optimizer_kwargs: dict = dict(),
        checkpoint_every = 1000,
        checkpoint_folder = './checkpoints',
        data_kwargs: Tuple[str, ...] = ['vertices', 'faces', 'face_edges', 'texts'],
        warmup_steps = 1000,
        use_wandb_tracking = False,
        config = None,
    ):
        super().__init__()
        self.register_buffer('step', torch.tensor(0))
        # experiment tracker

        self.use_wandb_tracking = use_wandb_tracking
        self.batch_size = batch_size
        self.loss_type = config['loss_type']

        if use_wandb_tracking:
            accelerator_kwargs['log_with'] = 'wandb'

        if 'kwargs_handlers' not in accelerator_kwargs:
            accelerator_kwargs['kwargs_handlers'] = [DEFAULT_DDP_KWARGS]

        self.accelerator = Accelerator(**accelerator_kwargs)
        self.dpo_beta = config['dpo_beta']

        self.model = model
        self.reference_model = reference_model
        self.reference_model.eval()

        optimizer = get_adam_optimizer(
            model.parameters(),
            lr = learning_rate * warmup_steps,
            wd = weight_decay,
            filter_by_requires_grad = True,
            **optimizer_kwargs
        )

        self.optimizer = OptimizerWithWarmupSchedule(
            accelerator = self.accelerator,
            optimizer = optimizer,
            scheduler = scheduler,
            scheduler_kwargs = scheduler_kwargs,
            warmup_steps = warmup_steps,
            max_grad_norm = max_grad_norm
        )

        self.dataloader = DataLoader(
            dataset,
            batch_size = batch_size,
            num_workers = 16,
            shuffle = True,
            drop_last = True,
            collate_fn = partial(custom_collate, pad_id = model.pad_id)
        )

        self.should_validate = exists(val_dataset)

        if self.should_validate:
            assert len(val_dataset) > 0, 'your validation dataset is empty'

            self.val_every = val_every
            self.val_num_batches = val_num_batches

            self.val_dataloader = DataLoader(
                val_dataset,
                batch_size = batch_size,
                num_workers = 16,
                shuffle = True,
                drop_last = True,
                collate_fn = partial(custom_collate, pad_id = model.pad_id)
            )

        if hasattr(dataset, 'data_kwargs') and exists(dataset.data_kwargs):
            assert is_bearable(dataset.data_kwargs, List[str])
            self.data_kwargs = dataset.data_kwargs
        else:
            self.data_kwargs = data_kwargs

        (
            self.model,
            self.dataloader,
            self.val_dataloader,
            self.optimizer.optimizer, 
            self.optimizer.scheduler,
        ) = self.accelerator.prepare(
            self.model,
            self.dataloader,
            self.val_dataloader,
            self.optimizer.optimizer, 
            self.optimizer.scheduler,
        )
        self.reference_model.to(self.accelerator.device)
        self.reference_model = self.reference_model.half()

        self.grad_accum_every = grad_accum_every
        self.num_train_steps = num_train_steps
        self.register_buffer('step', torch.tensor(0))

        self.checkpoint_every = checkpoint_every
        self.checkpoint_folder = Path(checkpoint_folder)
        self.checkpoint_folder.mkdir(exist_ok = True, parents = True)

        self.exp_name = exp_name


    def log(self, **data_kwargs):
        self.accelerator.log(data_kwargs, step = self.step.item())
    @property
    def device(self):
        return self.unwrapped_model.device

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def unwrapped_model(self):
        return self.accelerator.unwrap_model(self.model)

    @property
    def is_local_main(self):
        return self.accelerator.is_local_main_process

    def wait(self):
        return self.accelerator.wait_for_everyone()

    def print(self, msg):
        return self.accelerator.print(msg)
        
    def next_data_to_forward_kwargs(self, dl_iter) -> dict:
        data = next(dl_iter)

        if isinstance(data, tuple):
            forward_kwargs = dict(zip(self.data_kwargs, data))

        elif isinstance(data, dict):
            forward_kwargs = data
        else:
            # 抛出明确错误或提供默认值
            raise TypeError(f"Unsupported data type: {type(data)}. Expected tuple or dict.")

        return forward_kwargs

    def save(self, path, overwrite = True):
        path = Path(path)
        assert overwrite or not path.exists()
        
        pkg = dict(
            model = self.unwrapped_model.state_dict(),
            optimizer = self.optimizer.state_dict(),
            step = self.step.item(),
        )

        torch.save(pkg, str(path))
    
    def forward(self):
        best_loss = 10000
        step = self.step.item()
        dl_iter = cycle(self.dataloader)

        if self.should_validate:
            val_dl_iter = cycle(self.val_dataloader)
        num_val_batches = len(self.val_dataloader) #   self.val_num_batches # * self.grad_accum_every
        self.print(num_val_batches)
        self.print("-" * 50)

        while step < self.num_train_steps:

            for i in range(self.grad_accum_every):
                is_last = i == (self.grad_accum_every - 1)
                maybe_no_sync = partial(self.accelerator.no_sync, self.model) if not is_last else nullcontext

                iter_start = time.time()
                forward_kwargs = self.next_data_to_forward_kwargs(dl_iter)
                data_loaded = time.time()
                forward_kwargs['return_RL_logps'] = True

                # print('the face_num is:', pred_face_num)

                with torch.no_grad():
                    ref_logp_pos, ref_logp_neg = self.reference_model(**forward_kwargs)
                # forward_kwargs['return_RL_logps'] = True
                forward_kwargs['return_RL_loss'] = True
                forward_kwargs['ref_logps_pos'] = ref_logp_pos
                forward_kwargs['ref_logps_neg'] = ref_logp_neg
                forward_kwargs['rl_beta'] = self.dpo_beta
                forward_kwargs['rl_label_smooth'] = 0.3
                forward_kwargs['loss_type'] = self.loss_type
                with self.accelerator.autocast(), maybe_no_sync():
                    dpo_loss, sft_loss, chosen_rewards, rejected_rewards  = self.model(**forward_kwargs)
                    reward_margin = forward_kwargs['good_reward'] - forward_kwargs['bad_reward'] 
                    loss = reward_margin * dpo_loss + sft_loss
                    
                    forward_time = time.time()

                    self.accelerator.backward(loss / self.grad_accum_every)
                    
                    backword_time = time.time()

            self.log(
                dpo_loss = dpo_loss.item(), 
                sft_loss = sft_loss.item(),
                reward_chosen = chosen_rewards.item(),
                reward_reject = rejected_rewards.item(),
                margin = chosen_rewards.item() - rejected_rewards.item(),
                lr = self.optimizer.optimizer.param_groups[0]['lr'],
            )

            self.optimizer.step()
            self.optimizer.zero_grad()

            iter_end = time.time()
            self.print(f'total: {(iter_end - iter_start):.2f} | data: {(data_loaded - iter_start):.2f} | forward: {(forward_time - data_loaded):.2f} | backward: {(backword_time - forward_time):.2f} | optimize: {(iter_end - backword_time):.2f}')
            self.print(
                f'exp: {self.exp_name} | step: {step} | dpo_loss: {dpo_loss.item():.3f} | sft_loss: {sft_loss.item():.3f} | lr: {self.optimizer.optimizer.param_groups[0]["lr"]}')
            self.print(
                f'exp: {self.exp_name} | step: {step} | chosen rewards: {chosen_rewards.item():.3f} | rejected rewards: {rejected_rewards.item():.3f} | margin rewards: {chosen_rewards.item() - rejected_rewards.item():.3f}  ')

            if self.is_main and divisible_by(step, self.checkpoint_every):
                self.print(f'save last ...')
                checkpoint_num = step // self.checkpoint_every
                self.save(self.checkpoint_folder / f'mesh-transformer.ckpt.{step}.pt')

            step += 1
            self.step.add_(1)
            self.wait()

        self.print('training complete')
