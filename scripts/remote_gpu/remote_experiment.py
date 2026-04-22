#!/usr/bin/env python3
"""Gym-Ocean 远程 GPU 实验调度入口。

这个脚本只在本机运行，通过 SSH/tmux 在远程服务器启动实验。
它不承载训练逻辑，训练、评估和产物目录仍由 algorithms/<algo>/ 入口负责。
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence


WORKTREE_KEYS = (
    "gym_ocean",
    "gym_ocean_pinn",
    "gym_ocean_residual_rl",
    "gym_ocean_safe_rl",
    "gym_ocean_terrain_following",
)


@dataclass(frozen=True)
class HostSpec:
    """远程实验节点的稳定配置。"""

    ssh_name: str
    env_bin: str
    default_gpus: str
    role: str
    ready_for_queue: bool
    worktrees: Mapping[str, str]
    notes: str

    @property
    def python(self) -> str:
        return f"{self.env_bin}/python"


HOSTS: Dict[str, HostSpec] = {
    "5090": HostSpec(
        ssh_name="5090",
        env_bin="/home/wzh/anaconda3/envs/auv/bin",
        default_gpus="0",
        role="单卡正式训练、快速验证、强单卡算力实验",
        ready_for_queue=True,
        worktrees={
            "gym_ocean": "/home/wzh/gym-ocean",
            "gym_ocean_pinn": "/home/wzh/gym_ocean_pinn",
            "gym_ocean_residual_rl": "/home/wzh/gym_ocean_residual_rl",
            "gym_ocean_safe_rl": "/home/wzh/gym_ocean_safe_rl",
            "gym_ocean_terrain_following": "/home/wzh/gym_ocean_terrain_following",
        },
        notes="RTX 5090 D 32GB；已配置 auv、PyTorch CUDA、tmux、DeployKey。",
    ),
    "ouc-server": HostSpec(
        ssh_name="ouc-server",
        env_bin="/disk1/all_users_sed/yangwj/anaconda3/envs/auv/bin",
        default_gpus="0,1,2",
        role="多 seed、多配置、批量队列实验",
        ready_for_queue=True,
        worktrees={
            "gym_ocean": "/disk1/all_users_sed/yangwj/gym-ocean",
            "gym_ocean_pinn": "/disk1/all_users_sed/yangwj/gym_ocean_pinn",
            "gym_ocean_residual_rl": "/disk1/all_users_sed/yangwj/gym_ocean_residual_rl",
            "gym_ocean_safe_rl": "/disk1/all_users_sed/yangwj/gym_ocean_safe_rl",
            "gym_ocean_terrain_following": (
                "/disk1/all_users_sed/yangwj/gym_ocean_terrain_following"
            ),
        },
        notes="4x RTX 3090 24GB；默认使用 GPU 0/1/2，GPU 3 如忙碌则避开。",
    ),
    "2080ti": HostSpec(
        ssh_name="2080ti",
        env_bin="/home/wzh/anaconda3/envs/auv/bin",
        default_gpus="0",
        role="轻量 sanity/smoke test、小预算单卡队列",
        ready_for_queue=True,
        worktrees={
            "gym_ocean": "/home/wzh/gym-ocean",
            "gym_ocean_pinn": "/home/wzh/gym_ocean_pinn",
            "gym_ocean_residual_rl": "/home/wzh/gym_ocean_residual_rl",
            "gym_ocean_safe_rl": "/home/wzh/gym_ocean_safe_rl",
            "gym_ocean_terrain_following": "/home/wzh/gym_ocean_terrain_following",
        },
        notes="RTX 2080 Ti 11GB；已配置用户级 tmux，建议仅用于轻量 sanity/smoke 和小预算实验。",
    ),
}


RSYNC_EXCLUDES = (
    ".git",
    ".git/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".DS_Store",
    "*.pyc",
    "logs/",
    "results/",
    "runs/",
    "wandb/",
    "tensorboard/",
    ".remote_runs/",
    "algorithms/*/output/",
    "algorithms/*/result/",
)


def quote(value: str) -> str:
    return shlex.quote(value)


def slugify(value: str, default: str = "run") -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_.-")
    return slug[:48] or default


def strip_command_delimiter(command: Sequence[str]) -> Sequence[str]:
    if command and command[0] == "--":
        return command[1:]
    return command


def command_from_args(shell: Optional[str], command_parts: Sequence[str]) -> str:
    if shell:
        return shell
    parts = strip_command_delimiter(command_parts)
    if not parts:
        raise SystemExit("错误：submit 需要 --shell 或 -- 后面的实验命令。")
    return " ".join(quote(part) for part in parts)


def local_git_root(start: Optional[Path] = None) -> Path:
    cwd = start or Path.cwd()
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"错误：{cwd} 不在 git worktree 中。")
    return Path(result.stdout.strip())


def local_git_value(local_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(local_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip()
        raise SystemExit(f"错误：读取本地 git 状态失败：{detail}")
    return result.stdout.strip()


def local_git_dirty(local_root: Path) -> bool:
    return bool(local_git_value(local_root, "status", "--porcelain"))


def host_by_name(host_name: str) -> HostSpec:
    try:
        return HOSTS[host_name]
    except KeyError as exc:
        known = ", ".join(HOSTS)
        message = f"错误：未知服务器 {host_name!r}。可用服务器：{known}"
        raise SystemExit(message) from exc


def remote_dir_for_worktree(
    host: HostSpec,
    local_root: Path,
    remote_dir: Optional[str] = None,
) -> str:
    if remote_dir:
        return remote_dir
    key = local_root.name
    if key not in host.worktrees:
        known = ", ".join(WORKTREE_KEYS)
        raise SystemExit(
            f"错误：无法把本地 worktree {key!r} 映射到远程目录。"
            f"已知 worktree：{known}。可用 --remote-dir 显式指定。"
        )
    return host.worktrees[key]


def run_ssh(
    host: HostSpec,
    remote_command: str,
    *,
    input_text: Optional[str] = None,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", host.ssh_name, f"bash -lc {quote(remote_command)}"],
        input=input_text,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        check=check,
    )


def print_inventory() -> None:
    print("Gym-Ocean 远程 GPU 节点清单")
    print()
    for name, host in HOSTS.items():
        queue_state = "可自动排队" if host.ready_for_queue else "仅建议轻量验证"
        print(f"- {name}")
        print(f"  SSH: {host.ssh_name}")
        print(f"  角色: {host.role}")
        print(f"  默认 GPU: {host.default_gpus}")
        print(f"  队列状态: {queue_state}")
        print(f"  Python: {host.python}")
        print(f"  备注: {host.notes}")


def build_remote_script(
    host: HostSpec,
    *,
    remote_dir: str,
    run_dir: str,
    command: str,
    gpus: str,
) -> str:
    return f"""#!/usr/bin/env bash
set -o pipefail

RUN_DIR={quote(run_dir)}
COMMAND={quote(command)}

mkdir -p "$RUN_DIR"
cd {quote(remote_dir)}

export PATH={quote(host.env_bin)}:"$PATH"
export PYTHONPATH="$PWD:${{PYTHONPATH:-}}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES={quote(gpus)}

date -Is > "$RUN_DIR/started_at"
printf '%s\\n' "$COMMAND" > "$RUN_DIR/command.txt"
git rev-parse --short HEAD > "$RUN_DIR/git_head" 2>/dev/null || true
git branch --show-current > "$RUN_DIR/git_branch" 2>/dev/null || true

echo "== Gym-Ocean remote run =="
echo "workdir: $PWD"
echo "python: $(command -v python || true)"
echo "cuda_visible_devices: $CUDA_VISIBLE_DEVICES"
echo "command: $COMMAND"
echo

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true
echo

set +e
bash -c "$COMMAND"
exit_code=$?
set -e

printf '%s\\n' "$exit_code" > "$RUN_DIR/exit_code"
date -Is > "$RUN_DIR/finished_at"
exit "$exit_code"
"""


def ensure_remote_preflight(host: HostSpec, remote_dir: str) -> None:
    remote_command = " && ".join(
        [
            f"test -d {quote(remote_dir)}",
            f"test -x {quote(host.python)}",
            "command -v tmux >/dev/null",
        ]
    )
    result = run_ssh(host, remote_command, capture=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise SystemExit(
            "错误：远程预检失败。请先确认目录、auv 环境和 tmux。"
            f"\n服务器: {host.ssh_name}\n目录: {remote_dir}\n{detail}"
        )


def sync_worktree(
    host: HostSpec,
    *,
    local_root: Path,
    remote_dir: str,
    dry_run: bool = False,
    delete: bool = False,
) -> None:
    if not dry_run:
        run_ssh(host, f"mkdir -p {quote(remote_dir)}", check=True)

    args = ["rsync", "-az", "--human-readable", "--stats"]
    if dry_run:
        args.append("--dry-run")
    if delete:
        args.append("--delete")
    for pattern in RSYNC_EXCLUDES:
        args.extend(["--exclude", pattern])
    args.extend([f"{local_root}/", f"{host.ssh_name}:{remote_dir}/"])

    print("同步本地 worktree 到远程：")
    print(" ".join(quote(part) for part in args), flush=True)
    subprocess.run(args, check=True)


def sync_git_worktree(
    host: HostSpec,
    *,
    local_root: Path,
    remote_dir: str,
) -> None:
    branch = local_git_value(local_root, "branch", "--show-current")
    commit = local_git_value(local_root, "rev-parse", "HEAD")
    short_commit = local_git_value(local_root, "rev-parse", "--short", "HEAD")

    if local_git_dirty(local_root):
        print(
            "提示：本地 worktree 有未提交改动；git sync 只同步已提交的 HEAD。"
            "如需临时同步未提交文件，请显式使用 --method rsync。",
            flush=True,
        )

    remote_command = f"""
set -e
cd {quote(remote_dir)}
current_branch=$(git branch --show-current)
if [ "$current_branch" != {quote(branch)} ]; then
  echo "错误：远程目录当前分支为 $current_branch，期望 {quote(branch)}" >&2
  exit 2
fi
git fetch origin {quote(branch)} --quiet
git cat-file -e {quote(commit)}^{{commit}}
git reset --hard {quote(commit)}
git status --short --branch
git rev-parse --short HEAD
"""
    print("同步远程 worktree 到本地已提交 HEAD：")
    print(f"host={host.ssh_name} remote_dir={remote_dir} branch={branch} commit={short_commit}", flush=True)
    run_ssh(host, remote_command, check=True)


def cmd_check(args: argparse.Namespace) -> None:
    host_names = list(HOSTS) if args.all else [args.host]
    local_root = local_git_root()

    for host_name in host_names:
        host = host_by_name(host_name)
        remote_dir = remote_dir_for_worktree(host, local_root, args.remote_dir)
        print(f"\n== 检查 {host_name} ({remote_dir}) ==", flush=True)
        remote_command = f"""
set +e
echo "[base]"
hostname
whoami
echo
echo "[tmux]"
command -v tmux || true
tmux -V 2>/dev/null || true
echo
echo "[gpu]"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true
echo
echo "[python]"
{quote(host.python)} - <<'PY'
import importlib

def show(name):
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        print(f"{{name}}={{version}}")
    except Exception as exc:
        print(f"{{name}}=ERROR: {{exc}}")

show("gym_ocean")
show("gymnasium")
show("stable_baselines3")
show("scipy")
show("netCDF4")
try:
    import torch
    print(f"torch={{torch.__version__}} cuda={{torch.cuda.is_available()}} "
          f"cuda_version={{torch.version.cuda}} devices={{torch.cuda.device_count()}}")
    if torch.cuda.is_available():
        print(f"device0={{torch.cuda.get_device_name(0)}}")
except Exception as exc:
    print(f"torch=ERROR: {{exc}}")
PY
echo
echo "[git]"
cd {quote(remote_dir)} && pwd
git rev-parse --abbrev-ref HEAD
git rev-parse --short HEAD
git fetch origin --prune --quiet
git ls-remote --heads origin "$(git branch --show-current)" | head -1
"""
        run_ssh(host, remote_command, check=False)


def cmd_sync(args: argparse.Namespace) -> None:
    host = host_by_name(args.host)
    local_root = local_git_root()
    remote_dir = remote_dir_for_worktree(host, local_root, args.remote_dir)
    if args.method == "git":
        if args.dry_run:
            branch = local_git_value(local_root, "branch", "--show-current")
            short_commit = local_git_value(local_root, "rev-parse", "--short", "HEAD")
            print(
                "[dry-run] 将通过 git 同步远程："
                f" host={host.ssh_name} remote_dir={remote_dir} branch={branch} commit={short_commit}"
            )
            return
        if args.delete:
            raise SystemExit("错误：--delete 只适用于 --method rsync。")
        sync_git_worktree(host, local_root=local_root, remote_dir=remote_dir)
    else:
        sync_worktree(
            host,
            local_root=local_root,
            remote_dir=remote_dir,
            dry_run=args.dry_run,
            delete=args.delete,
        )


def cmd_submit(args: argparse.Namespace) -> None:
    host = host_by_name(args.host)
    if not host.ready_for_queue and not args.allow_limited:
        raise SystemExit(
            f"错误：{args.host} 当前标记为轻量验证节点，"
            "不默认提交 tmux 队列。"
            "如确实要用它，确认节点已配置 tmux/screen 后再加 --allow-limited。"
        )

    local_root = local_git_root()
    remote_dir = remote_dir_for_worktree(host, local_root, args.remote_dir)
    command = command_from_args(args.shell, args.command)
    gpus = args.gpus or host.default_gpus

    if args.sync:
        if args.sync_method == "git":
            if args.dry_run:
                branch = local_git_value(local_root, "branch", "--show-current")
                short_commit = local_git_value(local_root, "rev-parse", "--short", "HEAD")
                print(
                    "[dry-run] 提交前将通过 git 同步远程："
                    f" host={host.ssh_name} remote_dir={remote_dir} branch={branch} commit={short_commit}"
                )
            else:
                sync_git_worktree(host, local_root=local_root, remote_dir=remote_dir)
        else:
            sync_worktree(
                host,
                local_root=local_root,
                remote_dir=remote_dir,
                dry_run=args.dry_run,
                delete=False,
            )

    run_name = slugify(args.name or command.split()[0])
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    session = f"go_{timestamp}_{slugify(args.host)}_{run_name}"
    run_dir = f"{remote_dir}/.remote_runs/{session}"
    script_path = f"{run_dir}/run.sh"
    script = build_remote_script(
        host,
        remote_dir=remote_dir,
        run_dir=run_dir,
        command=command,
        gpus=gpus,
    )

    print(f"准备提交远程实验：{session}")
    print(f"服务器: {args.host}")
    print(f"目录: {remote_dir}")
    print(f"GPU: {gpus}")
    print(f"命令: {command}")

    if args.dry_run:
        print("\n[dry-run] 将写入远程 run.sh：")
        print(script)
        return

    ensure_remote_preflight(host, remote_dir)
    remote_command = (
        f"mkdir -p {quote(run_dir)} && "
        f"cat > {quote(script_path)} && "
        f"chmod +x {quote(script_path)} && "
        f"tmux new-session -d -s {quote(session)} "
        f"{quote(f'bash {script_path} > {run_dir}/run.log 2>&1')}"
    )
    run_ssh(host, remote_command, input_text=script, check=True)

    print("\n提交成功。")
    print(f"Run ID: {session}")
    print(f"状态: python scripts/remote_gpu/remote_experiment.py status {args.host}")
    print(f"日志: python scripts/remote_gpu/remote_experiment.py tail {args.host} {session}")


def cmd_status(args: argparse.Namespace) -> None:
    host = host_by_name(args.host)
    local_root = local_git_root()
    remote_dir = remote_dir_for_worktree(host, local_root, args.remote_dir)
    remote_command = f"""
set +e
cd {quote(remote_dir)}
echo "[tmux sessions]"
tmux list-sessions -F '#{{session_name}} #{{session_created_string}}' 2>/dev/null \
  | grep '^go_' || true
echo
echo "[recent runs]"
for d in .remote_runs/go_*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  code=$(cat "$d/exit_code" 2>/dev/null || printf 'running')
  started=$(cat "$d/started_at" 2>/dev/null || true)
  finished=$(cat "$d/finished_at" 2>/dev/null || true)
  printf '%s exit=%s started=%s finished=%s\\n' "$name" "$code" "$started" "$finished"
done | tail -n {int(args.limit)}
"""
    run_ssh(host, remote_command, check=False)


def cmd_tail(args: argparse.Namespace) -> None:
    host = host_by_name(args.host)
    local_root = local_git_root()
    remote_dir = remote_dir_for_worktree(host, local_root, args.remote_dir)
    flag = "-f" if args.follow else ""
    remote_log = f"{remote_dir}/.remote_runs/{args.run_id}/run.log"
    remote_command = f"tail -n {int(args.lines)} {flag} {quote(remote_log)}"
    run_ssh(host, remote_command, check=False)


def cmd_stop(args: argparse.Namespace) -> None:
    host = host_by_name(args.host)
    remote_command = f"tmux kill-session -t {quote(args.run_id)}"
    run_ssh(host, remote_command, check=False)
    print(f"已请求停止远程 session: {args.run_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gym-Ocean 远程 GPU 实验调度器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command_name", required=True)

    inventory = subparsers.add_parser("inventory", help="显示远程 GPU 节点清单")
    inventory.set_defaults(func=lambda args: print_inventory())

    check = subparsers.add_parser("check", help="检查远程节点环境")
    check.add_argument("host", nargs="?", choices=sorted(HOSTS), default="5090")
    check.add_argument("--all", action="store_true", help="检查所有服务器")
    check.add_argument("--remote-dir", help="显式指定远程 worktree 目录")
    check.set_defaults(func=cmd_check)

    sync = subparsers.add_parser("sync", help="同步当前本地 worktree 到远程")
    sync.add_argument("host", choices=sorted(HOSTS))
    sync.add_argument("--remote-dir", help="显式指定远程 worktree 目录")
    sync.add_argument(
        "--method",
        choices=("git", "rsync"),
        default="git",
        help="git 同步已提交 HEAD；rsync 临时同步未提交文件",
    )
    sync.add_argument("--dry-run", action="store_true", help="只展示将执行的同步动作")
    sync.add_argument(
        "--delete",
        action="store_true",
        help="删除远程多余文件，谨慎使用",
    )
    sync.set_defaults(func=cmd_sync)

    submit = subparsers.add_parser("submit", help="用 tmux 提交远程实验")
    submit.add_argument("host", choices=sorted(HOSTS))
    submit.add_argument("--name", help="实验短名称，会进入 tmux session/run id")
    submit.add_argument("--gpus", help="覆盖 CUDA_VISIBLE_DEVICES")
    submit.add_argument("--remote-dir", help="显式指定远程 worktree 目录")
    submit.add_argument("--sync", action="store_true", help="提交前先同步当前 worktree")
    submit.add_argument(
        "--sync-method",
        choices=("git", "rsync"),
        default="git",
        help="submit --sync 时的同步方式",
    )
    submit.add_argument("--dry-run", action="store_true", help="只打印远程脚本，不提交")
    submit.add_argument("--allow-limited", action="store_true", help="允许使用轻量节点")
    submit.add_argument("--shell", help="直接传入一整段 shell 命令")
    submit.set_defaults(func=cmd_submit)

    status = subparsers.add_parser("status", help="查看远程 tmux 与最近 run 状态")
    status.add_argument("host", choices=sorted(HOSTS))
    status.add_argument("--remote-dir", help="显式指定远程 worktree 目录")
    status.add_argument("--limit", type=int, default=20, help="最多显示多少条 run")
    status.set_defaults(func=cmd_status)

    tail = subparsers.add_parser("tail", help="查看远程 run 日志")
    tail.add_argument("host", choices=sorted(HOSTS))
    tail.add_argument("run_id")
    tail.add_argument("-n", "--lines", type=int, default=120)
    tail.add_argument("-f", "--follow", action="store_true")
    tail.add_argument("--remote-dir", help="显式指定远程 worktree 目录")
    tail.set_defaults(func=cmd_tail)

    stop = subparsers.add_parser("stop", help="停止远程 tmux session")
    stop.add_argument("host", choices=sorted(HOSTS))
    stop.add_argument("run_id")
    stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    submit_command: Sequence[str] = ()
    if raw_argv and raw_argv[0] == "submit" and "--" in raw_argv:
        delimiter = raw_argv.index("--")
        submit_command = raw_argv[delimiter + 1 :]
        raw_argv = raw_argv[:delimiter]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command_name == "submit":
        args.command = submit_command
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
