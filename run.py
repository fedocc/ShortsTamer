"""One-command entry point. Install only into this checkout's own environment."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    args = sys.argv[1:] or ["--live", "--media"]
    if sys.version_info < (3, 9):
        raise SystemExit("Use Python 3.9+ for the offline audit or 3.11/3.12 for the CPU profile.")
    if args[0] == "--audit-v4":
        from scripts.audit_retrieval import main as audit
        return audit(args[1:])
    if args[0] == "--audit":
        from scripts.audit_defense import main as audit
        return audit(args[1:])
    if args[0] == "--review":
        from scripts.review_pack import main as review
        return review(args[1:])
    if "--help" in args or "-h" in args:
        return subprocess.call([sys.executable, "-m", "scripts.reproduce", "--help"])
    env = ROOT / ".venv"
    exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        for path in (exe, shutil.which("python3.12"), shutil.which("python3.11")):
            if not path or not Path(path).is_file() or os.path.samefile(path, sys.executable):
                continue
            supported = subprocess.run([path, "-c", "import sys; sys.exit(sys.version_info[:2] not in "
                                        "((3, 11), (3, 12)))"]).returncode == 0
            if supported:
                return subprocess.call([path, str(ROOT / "run.py"), *args])
        raise SystemExit("Use Python 3.12 or 3.11 for the pinned CPU profile. "
                         "For a no-install check run python3 -S run.py --audit.")
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
    if not exe.exists():
        venv.create(env, with_pip=True)
    base = ROOT / "requirements.txt"
    with_media = {"--media", "--videos", "--gallery", "--complete", "--demo", "--v3-demo"}.intersection(args)
    req = ROOT / "requirements-media.txt" if with_media else base
    stamp = env / (".shortstamer-media" if req != base else ".shortstamer-requirements")
    digest = hashlib.sha256(base.read_bytes() + (req.read_bytes() if req != base else b"")).hexdigest()
    if not stamp.exists() or stamp.read_text() != digest:
        subprocess.run([exe, "-m", "pip", "install", "-r", req], check=True)
        stamp.write_text(digest)
    return subprocess.call([exe, "-m", "scripts.reproduce", *args])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
