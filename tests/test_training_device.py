from __future__ import annotations

import os
import subprocess
import sys


def test_training_import_disables_gpu_before_tensorflow_import() -> None:
    command = """
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import scripts.train
import tensorflow as tf
print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
print(f"VISIBLE_GPUS={len(tf.config.get_visible_devices('GPU'))}")
"""
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0"

    result = subprocess.run(
        [sys.executable, "-c", command],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert "CUDA_VISIBLE_DEVICES=-1" in result.stdout
    assert "VISIBLE_GPUS=0" in result.stdout