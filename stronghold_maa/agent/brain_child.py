"""等待宿主分配 Windows 作业，未收到许可字节之前不启动目标。"""
import os
import subprocess
import sys


if __name__ == "__main__":
    if os.name != "nt" or not os.path.isabs(sys.argv[1]) or os.read(0, 1) != b"1":
        raise SystemExit(2)
    raise SystemExit(subprocess.call(sys.argv[1:], stdin=sys.stdin.buffer, stdout=sys.stdout.buffer,
                                    stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW))
