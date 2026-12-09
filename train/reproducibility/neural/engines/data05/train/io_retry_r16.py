"""Retry atomic file replacement when Windows temporarily locks a checkpoint."""
import os
import time


def replace_retry(source, target, attempts=30, delay=1.0):
    """Never remove the previous checkpoint before replacement succeeds."""
    for i in range(attempts):
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if not (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)) or i + 1 == attempts:
                raise
            print(f'Archivo bloqueado: {target}; reintento {i+1}/{attempts-1}', flush=True)
            time.sleep(delay)


def cleanup_checkpoint(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        if not (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)):
            raise
        print(f'AVISO: corrida completa; checkpoint no eliminado: {path}: {exc}', flush=True)
