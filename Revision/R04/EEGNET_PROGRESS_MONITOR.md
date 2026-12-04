# EEGNet progress visibility

This patch changes **logging only**. It does not change:
- splits
- seeds
- architecture
- epochs
- optimizer
- scheduler
- checkpoint selection
- batch-size/OOM retry policy
- subject aggregation
- metrics

Each unfinished run folder immediately contains:

- `PROGRESS.json`
- `progress.log`

`PROGRESS.json` is updated during:
- run launch
- normalization
- epoch sampling
- mini-batch training
- validation
- epoch completion
- test prediction
- final save

To monitor the currently running model from another Colab cell:

```python
RUN_DIR = "/content/drive/MyDrive/.../05_EEGNET/runs/repXX_foldY_seedZZZZ"
!python "{PKG}/05_monitor_eegnet_run.py" --run-dir "{RUN_DIR}"
```

For continuous refresh:

```python
!python "{PKG}/05_monitor_eegnet_run.py" \
    --run-dir "{RUN_DIR}" \
    --watch \
    --interval 30
```

You can also inspect directly:

```python
from pathlib import Path
import json

p = Path(RUN_DIR) / "PROGRESS.json"
print(json.loads(p.read_text()))
```

or:

```python
!tail -n 30 "{RUN_DIR}/progress.log"
```

The training command remains the same:

```python
import subprocess,sys
subprocess.run([
    sys.executable,'-u',
    f'{PKG}/05_task_eegnet_resume.py',
    '--config',CFG,
    '--task',TASK,
    '--max-runs','5'
],check=True)
```

Optional: print mini-batch progress more frequently:

```python
'--progress-every-batches','5'
```

This changes only logging frequency, not training.
