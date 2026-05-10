from trainer import MeshTransformerTrainer
from model.hashmesh import MeshTransformer
from data.rignet import RigNetDataset
from data.magic import MagicDataset
from accelerate.utils import DistributedDataParallelKwargs
from utils import trackers
import os
import yaml
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config/hashmesh_pc_h20_ft_encoder_skelton_magic.yaml')
args = parser.parse_args()

with open(args.config, "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

transformer = MeshTransformer(
    dim=config['dim'],
    attn_depth=config['depth'],
    attn_dim_head=config.get('attn_dim_head', 64),
    max_seq_len=config['max_seq_len'],
    max_level_len=config['max_level_len'],
    max_joint_len=config.get('max_joint_len', 200),
    dropout=config['dropout'],
    num_discrete_coors=2**int(config['quant_bit']),
    conditioned_on_pc=config['conditioned_on_pc'],
    pc_encoder_name=config['pc_encoder_name'],
    pc_encoder_freeze=config['pc_encoder_freeze'],
    new_cond_proj=config.get('new_cond_proj', True),
)

num_params = sum([param.nelement() for param in transformer.parameters()])
print('Number of the whole model parameters: %.2f M' % (num_params / 1e6))

# Select dataset based on config
if 'rignet' in args.config:
    train_dataset = RigNetDataset(config, split='train')
    val_dataset = RigNetDataset(config, split='test')
else:
    train_dataset = MagicDataset(config, split='train')
    val_dataset = MagicDataset(config, split='test')


trainer = MeshTransformerTrainer(
    model=transformer,
    resume=config['resume'],
    dataset=train_dataset,
    val_dataset=val_dataset,
    val_every=config['val_every'],
    val_num_batches=config['val_num_batches'],
    num_train_steps=int(5e7),
    batch_size=config['batch_size'],
    learning_rate=config['learning_rate'],
    grad_accum_every=config['grad_accum_every'],
    warmup_steps=config['warmup_steps'],
    weight_decay=config['weight_decay'],
    use_wandb_tracking=True,
    checkpoint_every=config['checkpoint_every'],
    checkpoint_folder=os.path.join(config["logdir"], config["exp_name"]),
    ema_kwargs={
        "allow_different_devices": True,
    },
    exp_name=config["exp_name"],
    accelerator_kwargs={
        'kwargs_handlers': [
            DistributedDataParallelKwargs(find_unused_parameters=False)
        ]
    },
    config=config,
)


def main():
    with trackers(trainer, project_name='auto-connect', run_name=config["exp_name"], hps=config):
        trainer()


if __name__ == '__main__':
    main()
