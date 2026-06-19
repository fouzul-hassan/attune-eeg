import os
import torch
import hydra
import random
import numpy as np
from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from models import EEGEncoder, AudioEncoder, Extractor
from datasets import build_dataloader
from trainers import Stage1Trainer, Stage2Trainer


def setup_config(args: DictConfig) -> DictConfig:
    OmegaConf.set_struct(args, False)
    os.makedirs(args.log_dir, exist_ok=True)
    config_path = os.path.join(args.log_dir, 'train_config.yaml')
    OmegaConf.save(config=args, f=config_path)

    path_keys = [
        'log_dir',
        'metadata_path',
        'audio_dir',
        'eeg_dir',
    ]

    for key in path_keys:
        val = args.get(key)
        args[key] = Path(val)

    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_stage1(args):
    eeg_encoder = EEGEncoder().to(args.device)
    audio_encoder = AudioEncoder().to(args.device)

    train_loader = build_dataloader(args, stage=1, partition='train')
    val_loader = build_dataloader(args, stage=1, partition='val')
    test_loader = build_dataloader(args, stage=1, partition='test')

    s1_trainer = Stage1Trainer(
        args,
        eeg_encoder,
        audio_encoder,
        train_loader,
        val_loader,
        test_loader,
    )

    s1_trainer.train()
    s1_trainer.evaluate()


def run_stage2(args):
    extractor = Extractor(args).to(args.device)
    audio_encoder = AudioEncoder().to(args.device)
    pretrained_path = args.log_dir / 'Stage1' / 'last_best_checkpoint.pt'
    ckpt = torch.load(pretrained_path, map_location='cpu')
    extractor.eeg_encoder.load_state_dict(ckpt['eeg_encoder'])
    audio_encoder.load_state_dict(ckpt['audio_encoder'])

    for p in extractor.eeg_encoder.parameters():
        p.requires_grad = False

    train_loader = build_dataloader(args, stage=2, partition='train')
    val_loader = build_dataloader(args, stage=2, partition='val')
    test_loader = build_dataloader(args, stage=2, partition='test')

    s2_trainer = Stage2Trainer(
        args,
        extractor,
        audio_encoder,
        train_loader,
        val_loader,
        test_loader,
    )

    s2_trainer.train()
    s2_trainer.evaluate()


@hydra.main(version_base=None, config_path='config', config_name='config_KUL')
def main(args: DictConfig):
    args = setup_config(args)
    set_seed(args.seed)
    run_stage1(args)
    run_stage2(args)


if __name__ == '__main__':
    main()
