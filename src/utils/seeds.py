from __future__ import annotations

import os
import random
from typing import Optional


def set_global_seed(seed: int, deterministic_torch: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_seed(default: int = 42, env_var: str = "SEED") -> int:
    v: Optional[str] = os.getenv(env_var)
    return int(v) if v is not None else default

