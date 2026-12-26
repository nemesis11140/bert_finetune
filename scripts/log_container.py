"""把 API 进程的标准输出和标准错误同时写到 Docker 控制台和挂载目录。"""
from __future__ import annotations

import codecs
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from contextlib import closing, suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tempfile import NamedTemporaryFile


ANSI_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
LOG_BACKUPS = 2


def plain_text(text: str) -> str:
    """文件中保留每次进度更新，把终端的回车重画转成普通换行。"""
    return ANSI_CSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")


def replace_log(path: Path, updated: Path) -> None:
    if os.name != "nt":
        shutil.copymode(path, updated)
        updated.replace(path)
        return

    # Windows 的 rename 会带上临时文件的 ACL，ReplaceFileW 保留原日志的访问权限。
    import ctypes
    from ctypes import wintypes

    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                        wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID)
    replace.restype = wintypes.BOOL
    backup = updated.with_name(updated.name + ".bak")
    if not replace(str(path), str(updated), str(backup), 0, None, None):
        error = ctypes.WinError(ctypes.get_last_error())
        if not path.exists() and backup.exists():
            backup.replace(path)
        raise error
    backup.unlink()


def upgrade_log(path: Path) -> None:
    """旧版日志已经是 UTF-8。在写入进程启动前一次性清理并原子替换。"""
    if not path.is_file():
        return
    with path.open("rb") as source:
        if source.read(len(codecs.BOM_UTF8)) == codecs.BOM_UTF8:
            return
        source.seek(0)
        text = source.read().decode("utf-8")

    # 同目录暂存，让新文件从日志目录继承权限；Windows 替换时还要保留原文件的显式权限。
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as updated:
        updated.write(plain_text(text).encode("utf-8-sig"))
        updated.close()
        replace_log(path, Path(updated.name))


def main(log_path: str, command: list[str]) -> int:
    upgrade_log(Path(log_path))
    for suffix in range(1, LOG_BACKUPS + 1):
        upgrade_log(Path(f"{log_path}.{suffix}"))
    with closing(RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=LOG_BACKUPS, encoding="utf-8-sig",
    )) as log_file:
        log_file.terminator = ""  # 保留子进程输出自带的换行。
        logger = logging.getLogger("container")
        logger.setLevel(logging.INFO)
        logger.addHandler(log_file)

        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        ) as process:
            # Flask 开发模式还会启动重载子进程，停止容器时一并通知。
            def forward_signal(signum, _frame):
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signum)

            signal.signal(signal.SIGTERM, forward_signal)
            signal.signal(signal.SIGINT, forward_signal)
            for line in process.stdout:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                logger.info(plain_text(line.decode("utf-8", errors="replace")))
            status = process.wait()
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
