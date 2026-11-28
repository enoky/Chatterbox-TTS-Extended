"""
Locate or download the standalone DeepFilterNet `deep-filter` binary.

Used by Chatter.py for the DeepFilterNet3 denoise backend, and runnable on its
own so setup scripts (the Colab/RunPod notebooks) can fetch the binary ahead of
the first generation:

    python deepfilter_bin.py

The `deepfilternet` Python package isn't usable with this repo: it pins
numpy<2 and has no wheels for Python 3.12+. The official binary has the DFN3
model built in and no Python dependencies.
"""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request

DEEP_FILTER_VERSION = "0.5.6"
DEEP_FILTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepfilternet")
_URL = "https://github.com/Rikorose/DeepFilterNet/releases/download/v{ver}/deep-filter-{ver}-{target}"
# (platform.system(), normalized machine) -> (release target, SHA-256 of the v0.5.6 asset)
DEEP_FILTER_ASSETS = {
    ("Linux", "x86_64"): ("x86_64-unknown-linux-musl", "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f"),
    ("Darwin", "aarch64"): ("aarch64-apple-darwin", "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"),
    ("Windows", "x86_64"): ("x86_64-pc-windows-msvc.exe", "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915"),
}


def find_or_fetch_deep_filter(download=True):
    """
    Locate the deep-filter binary: $DEEP_FILTER_BIN, then `deep-filter` on PATH,
    then deepfilternet/ in the repo. If none is found and download is True,
    download the official release for this platform (checksum-verified) into
    deepfilternet/. Returns the path, or None if unavailable.
    """
    env_bin = os.environ.get("DEEP_FILTER_BIN")
    if env_bin:
        if os.path.isfile(env_bin):
            return env_bin
        print(f"[DENOISE] DEEP_FILTER_BIN={env_bin!r} does not exist.")
        return None
    on_path = shutil.which("deep-filter")
    if on_path:
        return on_path

    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    asset = DEEP_FILTER_ASSETS.get((platform.system(), machine))
    if asset is None:
        print(f"[DENOISE] No DeepFilterNet binary for {platform.system()}/{machine}; "
              "put `deep-filter` on PATH or set DEEP_FILTER_BIN.")
        return None
    target, sha256 = asset
    local = os.path.join(DEEP_FILTER_DIR, f"deep-filter-{DEEP_FILTER_VERSION}-{target}")
    if os.path.isfile(local):
        return local
    if not download:
        return None

    url = _URL.format(ver=DEEP_FILTER_VERSION, target=target)
    print(f"[DENOISE] Downloading DeepFilterNet binary (~30 MB, one time): {url}")
    os.makedirs(DEEP_FILTER_DIR, exist_ok=True)
    part = local + ".part"
    try:
        h = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != sha256:
            raise RuntimeError(f"checksum mismatch (got {h.hexdigest()})")
        os.chmod(part, 0o755)
        os.replace(part, local)
    except Exception as e:
        print(f"[DENOISE] DeepFilterNet download failed: {e}")
        if os.path.exists(part):
            try:
                os.remove(part)
            except Exception:
                pass
        return None
    return local


def main():
    """Fetch the binary if needed and check that it runs. Exit code 0 on success."""
    exe = find_or_fetch_deep_filter()
    if not exe:
        print("DeepFilterNet3 is unavailable; the DeepFilterNet3 backend will fall back to RNNoise.")
        return 1
    try:
        res = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
    except Exception as e:
        print(f"Found {exe}, but it could not run ({e}); the DeepFilterNet3 backend will fall back to RNNoise.")
        return 1
    if res.returncode != 0:
        print(f"Found {exe}, but `--version` exited {res.returncode}: {(res.stderr or res.stdout).strip()[-300:]}\n"
              "The DeepFilterNet3 backend will fall back to RNNoise.")
        return 1
    print(f"DeepFilterNet3 ready: {exe} ({res.stdout.strip()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
