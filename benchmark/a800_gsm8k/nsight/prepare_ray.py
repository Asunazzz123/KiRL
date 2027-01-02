"""Build disposable source overlays, leaving the six benchmark installations untouched."""

import re
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns

here = Path.cwd()
base = here.parent
mega = Path("/root/rlbench-mega")


def edit(path, old, new):
    path = Path(path)
    data = path.read_text()
    assert data.count(old) == 1, (old, path, data.count(old))
    path.write_text(data.replace(old, new))


def driver(path, name, phases):
    """After each time boundary, end the previous NVTX range and start the next."""
    for i, (line, stage) in enumerate(phases):
        key = "        " + line
        code = ["if rollout_id == 2:"]
        if i == 0:
            code += [
                "    import torch as _torch",
                '    _torch.cuda.nvtx.range_push("GSM8K_CAPTURE")',
                "    time.sleep(0.25)",
                f'    _torch.cuda.nvtx.range_push("bench/{name}/step3")',
            ]
        else:
            code += ["    _torch.cuda.nvtx.range_pop()"]
        if stage:
            code.append(f'    _torch.cuda.nvtx.range_push("stage/{stage}")')
        else:
            code += ["    _torch.cuda.nvtx.range_pop()", "    _torch.cuda.nvtx.range_pop()"]
        marker = "\n".join("        " + s for s in code)
        edit(path, key, (marker + "\n" + key) if i == 0 else (key + "\n" + marker))


for folder, original in (("verl", base / "verl"), ("slime", base / "slime"), ("mega", mega)):
    target = here / folder
    copytree(original / "src", target / "src", ignore=ignore_patterns("__pycache__", "*.pyc"))
    copy2(original / "run.sh", target / "run.sh")
    if folder == "mega":
        for f in ("launch.py", "mega_reward.py"):
            copy2(original / f, target / f)
        edit(
            target / "run.sh",
            "source src/scripts/models/qwen3.5-4B.sh",
            f'cd "{target}"\nexport PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"\nsource src/scripts/models/qwen3.5-4B.sh',
        )
    else:
        edit(
            target / "run.sh",
            'cd "$(dirname "$0")"' if folder == "slime" else 'source "$(dirname "$0")/env.sh"',
            f'cd "{target}"'
            if folder == "slime"
            else f'source "{original}/env.sh"\nexport PYTHONPATH="{target}/src:$PYTHONPATH"',
        )

edit("slime/run.sh", "root=$PWD", f'root="{base}/slime"')
# Keep the original short Ray socket path. AF_UNIX limits it to 107 bytes on this host.
edit("slime/src/train.py", '_temp_dir=os.path.abspath(".ray")', f'_temp_dir="{base}/slime/.ray"')
edit(
    "slime/run.sh",
    'export PYTHONPATH="$root/src:$root:$root/.."',
    f'export PYTHONPATH="{here}/slime/src:{here}/slime:$root:$root/.."',
)
edit("slime/run.sh", "src/train.py ", f'"{here}/slime/src/train.py" ')
copy2(base / "slime/gsm_adapter.py", "slime/gsm_adapter.py")
for name in ("ref_logprob_s", "old_logprob_s", "actor_update_s"):
    edit(
        "slime/src/slime/backends/fsdp_utils/actor.py",
        f'stage(self,"{name}"):',
        f'torch.cuda.nvtx.range("worker/{name}"), stage(self,"{name}"):',
    )
driver(
    "slime/src/train.py",
    "slime/grpo",
    [
        ("epoch0 = time.time()", "rollout"),
        ("tick1 = time.perf_counter()", "train"),
        ("tick2 = time.perf_counter()", "clear"),
        ("tick3 = time.perf_counter()", "publish"),
        ("tick4 = time.perf_counter()", None),
    ],
)
driver(
    "mega/src/train.py",
    "slime/ppo",
    [
        ("begin = time.time()", "rollout"),
        ("roll = time.time()", "release_rollout"),
        ("train_start = time.time()", "train"),
        ("train_end = time.time()", "restore_weights"),
        ("pub = time.time()", "publish"),
        ("published = time.time()", "restore_kv"),
        ("stop = time.time()", None),
    ],
)
edit(
    "mega/mega_reward.py",
    "    yield\n    torch.cuda.synchronize()",
    '    with torch.cuda.nvtx.range("worker/" + owner.role + "/" + name):\n        yield\n    torch.cuda.synchronize()',
)
for op in ("sleep", "wake_up"):
    p = "mega/src/slime/backends/megatron_utils/actor.py"
    edit(
        p,
        f"    def {op}(self) -> None:",
        f'    def {op}(self) -> None:\n        with torch.cuda.nvtx.range("worker/" + self.role + "/{op}"):\n            self._inner_{op}()\n\n    def _inner_{op}(self) -> None:',
    )
for op in ("destroy_process_groups", "reload_process_groups"):
    edit(
        p,
        "\n        " + op + "()\n",
        f'\n        with torch.cuda.nvtx.range("worker/" + self.role + "/{op}"):\n            {op}()\n',
    )

path = Path("verl/src/verl/trainer/ppo/ray_trainer.py")
v = path.read_text()
start = v.index('                metrics["bench/start"] = time.time()')
end = v.index('                metrics["bench/response_tokens"]', start)
block = v[start:end]


def mark(match):
    label = match[1].strip('"') if match[1].startswith('"') else "ref"
    return f'with torch.cuda.nvtx.range("stage/{label}"), ' + match[0][5:]


block = re.sub(r'with marked_timer\(("[a-z_]+"|str\(Role\.RefPolicy\)), timing_raw', mark, block)
assert "stage/update_actor" in block and "stage/update_weights" in block
v = (
    v[:start]
    + """                if self.global_steps == 3:
                    torch.cuda.nvtx.range_push("GSM8K_CAPTURE")
                    time.sleep(0.25)
                    torch.cuda.nvtx.range_push("bench/verl/step3")
"""
    + block
    + """                if self.global_steps == 3: time.sleep(0.15)
                if self.global_steps == 3:
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.nvtx.range_pop()
"""
    + v[end:]
)
# NVTX does not know these CSS color names without an optional matplotlib dependency.
for color, argb in (("olive", "0xff808000"), ("pink", "0xffffc0cb"), ("brown", "0xffa52a2a")):
    v = v.replace(f'color="{color}"', f"color={argb}")
edit("verl/src/verl/workers/engine_workers.py", 'color="olive"', "color=0xff808000")
path.write_text(v)
for p in (
    path,
    "slime/src/train.py",
    "mega/src/train.py",
    "mega/src/slime/backends/megatron_utils/actor.py",
    "mega/mega_reward.py",
    "slime/gsm_adapter.py",
):
    compile(Path(p).read_text(), str(p), "exec")
