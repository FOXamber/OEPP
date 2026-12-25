import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.parallel
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils.data.distributed
from torch.backends import cudnn

from dataset.dataset import Seq_action, load_action_embeddings, load_action_pool
from model import diffusion, temporal
from model.helpers import Logger, get_lr_schedule_with_warmup
from utils.args import get_args
from utils.eval import validate
from utils.training import Trainer


METRICS = ('EpochAcc@1', 'EpochAcc@5', 'Traj_Success_Rate', 'MIoU1', 'MIoU2', 'acc_a0', 'acc_aT')


def get_text_tensor(action_pool, action_text_dict):
    return torch.tensor([action_text_dict[action][0] for action in action_pool]).cuda()


def get_last_checkpoint(directory):
    return max(directory.glob('epoch*.pth.tar'), default=None)


def save_checkpoint(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    args = get_args()
    checkpoint_dir = Path(args.checkpoint_root) / (args.checkpoint_dir or 'pdpp')
    latest = get_last_checkpoint(checkpoint_dir)
    best = checkpoint_dir / 'best.pth.tar'
    if args.eval_only or args.resume:
        args.checkpoint = Path(args.checkpoint) if args.checkpoint else (best if args.eval_only else latest)
        if not args.checkpoint or not args.checkpoint.is_file():
            raise FileNotFoundError(f'No PDPP checkpoint found at {args.checkpoint or checkpoint_dir}')
    elif latest or best.exists():
        raise FileExistsError(f'PDPP run already exists at {checkpoint_dir}; use --resume or a new --checkpoint_dir')

    ngpus_per_node = torch.cuda.device_count()
    if ngpus_per_node == 0:
        raise RuntimeError('PDPP requires a CUDA-capable GPU.')
    if args.eval_only:
        args.distributed = False
        main_worker(0 if args.gpu is None else args.gpu, ngpus_per_node, args, checkpoint_dir, latest)
        return

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    if not args.distributed:
        raise ValueError('Launch PDPP with --multiprocessing-distributed on a single node.')
    if args.epochs < 1 or args.n_train_steps < 1 or args.save_freq < 1:
        raise ValueError('--epochs, --n_train_steps, and --save_freq must be positive')
    if args.multiprocessing_distributed:
        args.world_size *= ngpus_per_node
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args, checkpoint_dir, latest))
    else:
        main_worker(args.gpu, ngpus_per_node, args, checkpoint_dir, latest)


def main_worker(gpu, ngpus_per_node, args, checkpoint_dir, latest):
    args.gpu = gpu
    if gpu is not None:
        torch.cuda.set_device(gpu)
    if args.distributed:
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        if gpu is not None:
            args.batch_size //= ngpus_per_node
            args.batch_size_val //= ngpus_per_node
            args.num_thread_reader //= ngpus_per_node
        if args.batch_size < 1 or args.batch_size_val < 1:
            raise ValueError('Training and validation batch sizes must be at least the GPU count')
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    try:
        run(args, checkpoint_dir, latest)
    finally:
        if args.distributed:
            dist.destroy_process_group()


def run(args, checkpoint_dir, latest):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cudnn.benchmark = bool(args.cudnn_benchmark)
    if args.verbose and args.rank == 0:
        print(args)

    settings = {name: getattr(args, name) for name in
                ('split', 'horizon', 'feat', 'is_pad', 'n_diffusion_steps', 'class_dim', 'horizon_dim')}
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if checkpoint['settings'] != settings:
            raise ValueError(f'PDPP checkpoint settings {checkpoint["settings"]} do not match {settings}')
        if args.rank == 0:
            print(f'Loaded checkpoint {args.checkpoint} (epoch {checkpoint["epoch"]})')

    args.action_dim, action_embeddings = load_action_embeddings('data', args.feat)
    args.observation_dim = args.action_dim * 3
    base_text = get_text_tensor(load_action_pool('data', args.split, 'base'), action_embeddings)
    temporal_model = temporal.TemporalUnet(
        args, args.action_dim + args.observation_dim + args.class_dim + args.horizon_dim,
        dim=256, dim_mults=(1, 2, 4),
    )
    model = diffusion.GaussianDiffusion(
        temporal_model, args.horizon, args.observation_dim, args.action_dim, args.horizon_dim, args.class_dim,
        args.n_diffusion_steps, loss_type='Weighted_MSE', clip_denoised=True,
    )

    if args.eval_only and checkpoint is not None:
        model.load_state_dict(checkpoint['ema'])
        model.cuda()
        novel_text = get_text_tensor(load_action_pool('data', args.split, 'novel'), action_embeddings)
        evaluate('Test_base', make_loader(args, 2), model, args, base_text)
        evaluate('Test1_novel', make_loader(args, 1), model, args, novel_text)
        return

    train_loader = make_loader(args, 0)
    if len(train_loader) == 0:
        raise ValueError('No full training batch; lower --batch_size')
    evaluation = None
    if args.evaluate:
        novel_text = get_text_tensor(load_action_pool('data', args.split, 'novel'), action_embeddings)
        evaluation = (
            make_loader(args, 3),
            (('Test_base', make_loader(args, 2), base_text),
             ('Test1_novel', make_loader(args, 1), novel_text)),
        )

    if args.pretrain_cnn_path and not args.resume:
        model.load_state_dict(torch.load(args.pretrain_cnn_path, map_location='cpu', weights_only=True))
    model.cuda()
    trainer = Trainer(model, train_loader, None, None, None, args.ema_decay, args.lr,
                      args.gradient_accumulate_every, args.step_start_ema, args.update_ema_every, args.log_freq)
    scheduler = get_lr_schedule_with_warmup(trainer.optimizer, args.n_train_steps * args.epochs)
    best = (-1.0, -1.0)
    best_path = checkpoint_dir / 'best.pth.tar'
    if checkpoint:
        if 'model' not in checkpoint:
            raise ValueError('--resume requires an epoch checkpoint, not the evaluation-only best checkpoint')
        args.start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['model'])
        trainer.ema_model.load_state_dict(checkpoint['ema'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer'])
        trainer.step = checkpoint['step']
        scheduler.load_state_dict(checkpoint['scheduler'])
        best = checkpoint['best']

        if args.evaluate and best_path.is_file():
            saved_best = torch.load(best_path, map_location='cpu', weights_only=True)
            if saved_best['settings'] != settings:
                raise ValueError(f'Existing best checkpoint at {best_path} has different PDPP settings')
            best = max(best, saved_best['best'])
            del saved_best
        del checkpoint
    device_ids = [args.gpu] if args.gpu is not None else None
    # Keep EMA state updates on the original module, without DDP's state-dict prefix.
    trainer.training_model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=device_ids, find_unused_parameters=True
    )
    logger = None
    if args.rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger = Logger(os.path.join(args.log_root, args.checkpoint_dir or 'pdpp'))
        logger.log_info(args)

    for epoch in range(args.start_epoch + 1, args.epochs + 1):
        train_loader.sampler.set_epoch(epoch - 1)
        values = trainer.train(args.n_train_steps, True, args, scheduler, base_text)
        record_metrics('Train1', ('EpochLoss', *METRICS), values, args, logger, epoch)

        new_best = False
        if evaluation is not None:
            val_loader, test_loaders = evaluation
            accuracy, _, success_rate, *_ = evaluate('Val1', val_loader, trainer.ema_model, args,
                                                      base_text, logger, epoch)
            score = (success_rate, accuracy)
            if score > best:
                best = score
                new_best = True
            for prefix, loader, text in test_loaders:
                evaluate(prefix, loader, trainer.ema_model, args, text, logger, epoch)

        save_latest = epoch % args.save_freq == 0 or epoch == args.epochs
        if args.rank != 0 or not (new_best or save_latest):
            continue
        state = {
            'epoch': epoch, 'settings': settings, 'model': model.state_dict(),
            'ema': trainer.ema_model.state_dict(), 'optimizer': trainer.optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'step': trainer.step, 'best': best,
        }
        if new_best:
            save_checkpoint({key: state[key] for key in ('epoch', 'settings', 'ema', 'best')}, best_path)
            print(f'Saved validation-best checkpoint: {best_path}')
        if save_latest:
            path = checkpoint_dir / f'epoch{epoch:04d}.pth.tar'
            save_checkpoint(state, path)
            if latest is not None and latest != path:
                latest.unlink()
            latest = path


def make_loader(args, partition):
    dataset = Seq_action(root='data', split=args.split, feat=args.feat, T=args.horizon,
                         is_pad=args.is_pad, is_total=0, is_val=partition)
    training = partition == 0
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=training) if args.distributed else None
    return torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size if training else args.batch_size_val,
        shuffle=training and sampler is None, drop_last=training, num_workers=args.num_thread_reader,
        pin_memory=training and args.pin_memory, sampler=sampler,
    )


def record_metrics(prefix, names, values, args, logger=None, epoch=None):
    metrics = torch.stack([value.reshape(()) for value in values])
    if args.distributed:
        metrics = metrics.cuda()
        dist.all_reduce(metrics)
        metrics /= args.world_size
    values = metrics.tolist()
    if args.rank == 0:
        print(f'{prefix}: ' + ', '.join(f'{name}={value:.4f}' for name, value in zip(names, values)))
        if logger is not None:
            for name, value in zip(names, values):
                logger.log_scalar(value, f'{prefix}/{name}', epoch)
            logger.flush()
    return values


def evaluate(prefix, loader, model, args, text_tensor, logger=None, epoch=None):
    metrics = validate(loader, None, None, None, model, args, text_tensor)
    return record_metrics(prefix, METRICS, metrics, args, logger, epoch)


if __name__ == '__main__':
    main()
