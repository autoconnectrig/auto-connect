from trainer_RL import RLMeshTransformerTrainer
from model.hashmesh_RL import MeshTransformer
from data.magic_RL import MagicDataset
from accelerate.utils import DistributedDataParallelKwargs
from utils import trackers
import os
import yaml
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config/hashmesh_pc_h20_ft_encoder_skelton_magic_RL.yaml')
args = parser.parse_args()

with open(args.config, "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

transformer = MeshTransformer(
    dim=config['dim'],
    attn_depth=config['depth'],
    attn_dim_head=config.get('attn_dim_head', 64),
    max_seq_len=config['max_seq_len'],
    max_level_len=config['max_level_len'],
    dropout=config['dropout'],
    num_discrete_coors=2**int(config['quant_bit']),
    conditioned_on_pc=config['conditioned_on_pc'],
    pc_encoder_name=config['pc_encoder_name'],
    pc_encoder_freeze=config['pc_encoder_freeze'],
)

transformer_ref = MeshTransformer(
    dim=config['dim'],
    attn_depth=config['depth'],
    attn_dim_head=config.get('attn_dim_head', 64),
    max_seq_len=config['max_seq_len'],
    max_level_len=config['max_level_len'],
    dropout=config['dropout'],
    num_discrete_coors=2**int(config['quant_bit']),
    conditioned_on_pc=config['conditioned_on_pc'],
    pc_encoder_name=config['pc_encoder_name'],
    pc_encoder_freeze=config['pc_encoder_freeze'],
)

if config['resume']:
    if os.path.exists(config['resume']):
        print(f"Loading checkpoint from: {config['resume']}")
        transformer.load(config['resume'], strict=False)
        transformer_ref.load(config['resume'], strict=False)
    else:
        raise FileNotFoundError(f"Checkpoint not found: {config['resume']}")

num_params = sum([param.nelement() for param in transformer.parameters()])
print('Number of the whole model parameters: %.2f M' % (num_params / 1e6))

# Dataset for DPO training
train_dataset = MagicDataset(config)
val_dataset = MagicDataset(config)

trainer = RLMeshTransformerTrainer(
    model=transformer,
    reference_model=transformer_ref,
    dataset=train_dataset,
    val_dataset=val_dataset,
    val_every=config['val_every'],
    val_num_batches=config['val_num_batches'],
    num_train_steps=config['num_train_steps'],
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
