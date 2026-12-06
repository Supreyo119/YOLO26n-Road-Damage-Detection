"""Train on two CUDA devices and archive verified checkpoints."""

import os, sys, json, time, zipfile, hashlib
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.utils import RANK

# Verify and atomically replace the checkpoint archive.
def archive_checkpoints(run_dir, archive):
    run_dir, archive = Path(run_dir), Path(archive)
    paths = [run_dir / 'weights' / name for name in ('best.pt', 'last.pt')]
    if not all(p.is_file() and p.stat().st_size > 0 for p in paths):
        return False
    # PyTorch checkpoints use ZIP serialization; verify before replacing a good archive.
    for p in paths:
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise RuntimeError(f'Incomplete checkpoint: {p}')
    manifest = {'saved_at': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    tmp = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as z:
        for p in paths:
            z.write(p, arcname=p.name)
        for name in ('results.csv', 'args.yaml', 'run_config.json'):
            p = run_dir / name
            if p.is_file(): z.write(p, arcname=name)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for p in paths:
            assert hashlib.sha256(z.read(p.name)).hexdigest() == manifest['sha256'][p.name]
    os.replace(tmp, archive)
    print(f'CHECKPOINT ZIP READY: {archive}', flush=True)
    return True

def main():
    # Read the Kaggle run configuration and check the time budget.
    cfg = json.loads(Path(sys.argv[1]).read_text())
    initial_batch = int(sys.argv[2])
    resume_path = sys.argv[3] if len(sys.argv) > 3 else None
    if initial_batch < 16 or initial_batch % 2:
        raise ValueError('Global batch must be even and >=16.')
    remaining = cfg['soft_deadline'] - time.time()
    if remaining < 300:
        raise RuntimeError('Too little training time remains.')
    model = YOLO(resume_path or cfg['model'])
    def start(trainer):
        # Recompute AFTER model/DDP/dataloader setup to include all setup time.
        remaining = cfg['soft_deadline'] - time.time()
        if remaining <= 0:
            raise RuntimeError('Training budget exhausted during setup.')
        trainer.args.time = remaining / 3600
    def epoch_end(trainer):
        # The time option may extend the library epoch schedule; retain the requested cap.
        trainer.stop |= trainer.epoch + 1 >= cfg['epochs']
    def saved(trainer):
        if RANK in (-1, 0):
            archive_checkpoints(cfg['run_dir'], cfg['zip_path'])
    model.add_callback('on_train_start', start)
    model.add_callback('on_train_epoch_end', epoch_end)
    model.add_callback('on_model_save', saved)
    model.add_callback('on_train_end', saved)
    # Launch distributed fine-tuning with the requested global batch size.
    model.train(data=cfg['data'], epochs=cfg['epochs'], imgsz=cfg['imgsz'],
                batch=initial_batch, device=[0, 1], workers=cfg['workers'],
                project=str(Path(cfg['run_dir']).parent), name=Path(cfg['run_dir']).name,
                exist_ok=True, patience=20, plots=True, save=True, save_period=-1,
                time=remaining / 3600, resume=bool(resume_path), amp=True, cache=False)
    if RANK in (-1, 0):
        archive_checkpoints(cfg['run_dir'], cfg['zip_path'])

if __name__ == '__main__':
    main()
