"""Run inside the image. Validate the installed release against its RECORD."""
import base64
import hashlib
from importlib.metadata import distribution

wheel = distribution('vllm')
assert wheel.version == '0.35.0', wheel.version
checked = 0
manifest = hashlib.sha256()
for f in sorted(wheel.files, key=str):
    if not f.hash or not str(f).startswith('vllm/'):
        continue
    with f.locate().open('rb') as src:
        digest = hashlib.file_digest(src, f.hash.mode).digest()
    if base64.urlsafe_b64encode(digest).decode().rstrip('=') != f.hash.value:
        raise ValueError(f'Wheel file differs: {f}')
    manifest.update(str(f).encode() + digest)
    checked += 1
assert checked
print(wheel.version, checked, manifest.hexdigest())
