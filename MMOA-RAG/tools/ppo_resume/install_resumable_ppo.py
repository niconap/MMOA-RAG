#!/usr/bin/env python3
"""Guarded, idempotent patch of the user's existing custom MMOA-RAG PPO trainer.

Only installs checkpoint/data-iterator orchestration; leaves PPO loss/reward code untouched.
Valid only for PEFT LoRA, single-node 1/4 GPU DDP without FSDP/DeepSpeed.
DO NOT USE on an ongoing Slurm allocation without validating an interrupted/resumed test.
"""
from pathlib import Path
import ast
import shutil
import sys

p = Path('LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py')
if not p.is_file():
    raise SystemExit(f'Missing trainer: {p}. Run in project root.')
s = p.read_text()
if '_mmoa_save_resume_checkpoint' in s:
    raise SystemExit('Resume patch already installed. Refusing to apply twice.')
for must in [
    'def ppo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:',
    'raise ValueError("`resume_from_checkpoint` will be supported in the future version.")',
    'dataiter = iter(self.dataloader)',
    'for step in tqdm(range(max_steps), disable=not self.is_local_process_zero()):',
    'if (step + 1) % self.args.save_steps == 0:  # save checkpoint',
    'self.kl_ctl.value = min(0.20, max(0.06, self.kl_ctl.value))',
]:
    if must not in s:
        raise SystemExit(f'Expected local source anchor missing; NOTHING CHANGED: {must}')
if s.count('if (step + 1) % self.args.save_steps == 0:  # save checkpoint') != 1:
    raise SystemExit('Ambiguous save block; NOTHING CHANGED')
backup = p.with_name(p.name + '.before_resume')
if backup.exists():
    raise SystemExit(f'Backup already exists: {backup}; do not overwrite it')

# Imports inserted without touching author imports.
s = s.replace('class CustomPPOTrainer_QSG(', '''import numpy as _mmoa_np
from pathlib import Path as _MmoaPath
from peft import get_peft_model_state_dict as _mmoa_get_adapter
from peft import set_peft_model_state_dict as _mmoa_set_adapter

class CustomPPOTrainer_QSG(''', 1)

methods = '''    # === MMOA resume support (only active with MMOA_RESUMABLE_PPO=1) ===
    def prepare_dataloader(self, dataset, data_collator=None):
        # TRL 0.9.6 creates a shuffled, drop_last=True DataLoader.
        # Preserve those semantics, but give its sampler an independent,
        # fixed generator so replay on another Slurm allocation is possible.
        if os.environ.get("MMOA_RESUMABLE_PPO") != "1":
            return super().prepare_dataloader(dataset, data_collator)
        from datasets import Dataset
        if isinstance(dataset, Dataset):
            dataset = self._remove_unused_columns(dataset)
        gen = torch.Generator()
        gen.manual_seed(int(self.config.seed))
        return torch.utils.data.DataLoader(
            dataset, batch_size=self.config.batch_size,
            collate_fn=data_collator, shuffle=True, drop_last=True,
            generator=gen,
        )

    def _mmoa_resume_meta(self, completed_step, total_steps):
        return dict(
            version=1,
            completed_step=int(completed_step),
            total_steps=int(total_steps),
            world_size=int(self.accelerator.num_processes),
            per_device_batch=int(self.args.per_device_train_batch_size),
            gradient_accumulation=int(self.args.gradient_accumulation_steps),
            buffer_size=int(self.finetuning_args.ppo_buffer_size),
            dataset_size=len(self.dataset),
            seed=int(self.config.seed),
        )

    def _mmoa_save_resume_checkpoint(self, checkpoint, completed_step, total_steps):
        checkpoint = _MmoaPath(checkpoint)
        rank = self.accelerator.process_index
        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            raise RuntimeError('Resumable PPO supports ordinary DDP, not FSDP/DeepSpeed.')
        checkpoint.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        meta = self._mmoa_resume_meta(completed_step, total_steps)
        # Save per-worker stochastic state. All ranks MUST participate.
        rng = {
            'python': random.getstate(),
            'numpy': _mmoa_np.random.get_state(),
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device=torch.cuda.current_device()),
        }
        tmp = checkpoint / f'mmoa_rng_rank{rank}.pt.tmp'
        torch.save(rng, tmp)
        os.replace(tmp, checkpoint / f'mmoa_rng_rank{rank}.pt')
        if rank == 0:
            unwrapped = self.accelerator.unwrap_model(self.model)
            if not hasattr(unwrapped.pretrained_model, 'peft_config'):
                raise RuntimeError('Expected a PEFT LoRA model, refusing full-model checkpoint.')
            payload = {
                'meta': meta,
                'adapter': {k: v.detach().cpu().clone()
                            for k, v in _mmoa_get_adapter(unwrapped.pretrained_model).items()},
                'value_head': {k: v.detach().cpu().clone()
                               for k, v in unwrapped.v_head.state_dict().items()},
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.lr_scheduler.state_dict(),
                'kl_value': float(self.kl_ctl.value),
                'trl_current_step': int(self.current_step),
            }
            if self.config.use_score_scaling or self.config.use_score_norm:
                payload['running'] = {
                    k: getattr(self.running, k, None)
                    for k in ('mean', 'var', 'std', 'count')
                }
            tmp = checkpoint / 'mmoa_training_state.pt.tmp'
            torch.save(payload, tmp)
            os.replace(tmp, checkpoint / 'mmoa_training_state.pt')
        self.accelerator.wait_for_everyone()
        if rank == 0:
            # Marker is created *last*. Never resume a partially written dir.
            tmp = checkpoint / '_MMOA_RESUME_COMPLETE.tmp'
            tmp.write_text(f'{completed_step}\\n')
            os.replace(tmp, checkpoint / '_MMOA_RESUME_COMPLETE')
            logger.info('MMOA_RESUME_CHECKPOINT_COMPLETE step=%s dir=%s', completed_step, checkpoint)
        self.accelerator.wait_for_everyone()

    def _mmoa_restore_checkpoint(self, path, dataiter, max_steps):
        checkpoint = _MmoaPath(path)
        rank = self.accelerator.process_index
        if not (checkpoint / '_MMOA_RESUME_COMPLETE').is_file():
            raise RuntimeError(f'Incomplete checkpoint: {checkpoint}')
        payload_path = checkpoint / 'mmoa_training_state.pt'
        rng_path = checkpoint / f'mmoa_rng_rank{rank}.pt'
        if not payload_path.is_file() or not rng_path.is_file():
            raise RuntimeError(f'Missing PPO training state for rank {rank} in {checkpoint}')
        saved = torch.load(payload_path, map_location='cpu', weights_only=False)
        meta = saved['meta']
        completed = int(meta['completed_step'])
        if meta != self._mmoa_resume_meta(completed, max_steps):
            raise RuntimeError(f'PPO config/dataset/world-size mismatch: {meta}')
        if not 0 <= completed <= max_steps:
            raise RuntimeError(f'Invalid resume step {completed}')
        unwrapped = self.accelerator.unwrap_model(self.model)
        _mmoa_set_adapter(unwrapped.pretrained_model, saved['adapter'], adapter_name='default')
        unwrapped.v_head.load_state_dict(saved['value_head'], strict=True)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.lr_scheduler.load_state_dict(saved['scheduler'])
        self.kl_ctl.value = float(saved['kl_value'])
        self.current_step = int(saved['trl_current_step'])
        if 'running' in saved:
            for k, v in saved['running'].items():
                if v is not None:
                    setattr(self.running, k, v)
        # Replay ONLY the DataLoader, not the model, until next unprocessed batch.
        # The fixed sampler generator reproduces the same order on all ranks.
        for _ in range(completed):
            try:
                next(dataiter)
            except StopIteration:
                dataiter = iter(self.dataloader)
                next(dataiter)
        # Replaying DataLoader can use RNG. Restore stochastic state AFTER replay.
        rng = torch.load(rng_path, map_location='cpu', weights_only=False)
        random.setstate(rng['python'])
        _mmoa_np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['cpu'])
        torch.cuda.set_rng_state(rng['cuda'], device=torch.cuda.current_device())
        self.state.global_step = completed
        self.accelerator.wait_for_everyone()
        logger.info('MMOA_RESUME_RESTORED rank=%s step=%s/%s', rank, completed, max_steps)
        return dataiter, completed

    # === End MMOA resume support ===

'''
needle = '    def ppo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:'
assert s.count(needle) == 1
s = s.replace(needle, methods + needle, 1)
# Remove the rejection. Guard use of resume behind explicit environment gate.
old = '''        if resume_from_checkpoint is not None:
            raise ValueError("`resume_from_checkpoint` will be supported in the future version.")'''
new = '''        if resume_from_checkpoint is not None and os.environ.get("MMOA_RESUMABLE_PPO") != "1":
            raise ValueError("Set MMOA_RESUMABLE_PPO=1 to use the validated resume path.")'''
assert s.count(old) == 1
s = s.replace(old,new,1)
# Restore model/optimizer/scheduler/RNG after dataloader creation, before rollouts.
old = '''        dataiter = iter(self.dataloader)
        loss_meter = AverageMeter()'''
new = '''        dataiter = iter(self.dataloader)
        start_step = 0
        if resume_from_checkpoint is not None:
            dataiter, start_step = self._mmoa_restore_checkpoint(
                resume_from_checkpoint, dataiter, max_steps
            )
        loss_meter = AverageMeter()'''
assert s.count(old) == 1
s=s.replace(old,new,1)
old='for step in tqdm(range(max_steps), disable=not self.is_local_process_zero()):'
new='for step in tqdm(range(start_step, max_steps), disable=not self.is_local_process_zero()):'
assert s.count(old)==1
s=s.replace(old,new,1)
# Save complete PPO state at existing checkpoints; save on a deadline/last step too.
old='''            if (step + 1) % self.args.save_steps == 0:  # save checkpoint
                self.save_model(
                    os.path.join(self.args.output_dir, "{}-{}".format(PREFIX_CHECKPOINT_DIR, self.state.global_step))
                )
                self.callback_handler.on_save(self.args, self.state, self.control)'''
new='''            mmoa_deadline = int(os.environ.get('MMOA_PPO_STOP_EPOCH', '0'))
            mmoa_time_up = mmoa_deadline > 0 and time.time() >= mmoa_deadline
            mmoa_test_stop = int(os.environ.get('MMOA_PPO_STOP_AFTER_STEP', '0'))
            mmoa_pause = mmoa_time_up or (mmoa_test_stop > 0 and step + 1 >= mmoa_test_stop)
            mmoa_save_due = (
                (step + 1) % self.args.save_steps == 0
                or (step + 1) == max_steps
                or mmoa_pause
            )
            if mmoa_save_due:
                checkpoint_dir = os.path.join(
                    self.args.output_dir,
                    "{}-{}".format(PREFIX_CHECKPOINT_DIR, self.state.global_step),
                )
                self.save_model(checkpoint_dir)
                if os.environ.get('MMOA_RESUMABLE_PPO') == '1':
                    self._mmoa_save_resume_checkpoint(
                        checkpoint_dir, self.state.global_step, max_steps
                    )
                self.callback_handler.on_save(self.args, self.state, self.control)
            if mmoa_pause:
                logger.warning('MMOA_PPO_PAUSED_AT_STEP %s (deadline or test stop)', self.state.global_step)
                break'''
assert s.count(old)==1, 'Save block changed; inspect before applying'
s=s.replace(old,new,1)
# Python syntax and target boundaries verified before modifying the original.
ast.parse(s,filename=str(p))
backup.write_text(p.read_text())
p.write_text(s)
print('PASS: Installed resumable PPO patch')
print('Original backup:',backup)
print('Trainer:',p)
print('Re-run python -m py_compile',p)
