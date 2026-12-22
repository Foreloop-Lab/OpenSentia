# Verify a wheel

`0.0.1alpha0` normalizes to `0.0.1a0` in Python. For each candidate keep the public source commit, exact filename and SHA-256 with your experiment. A version string alone cannot identify a private rebuild.

Obtain `SHA256SUMS` from the trusted release record. In a directory containing that file and the selected wheel, compute the digest and compare it with the matching entry before installing. A checksum does not authenticate the publisher.

```bash
python -c "from pathlib import Path; import hashlib; print(Path('SHA256SUMS').read_text()); print([(p.name, hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()) for p in Path('.').glob('opensentia-*.whl')])"
```

Stop on any mismatch. Inspect the wheel’s `.dist-info/licenses` and `.dist-info/sboms` for notices and native inventory. The public pair contains only the framework wheels for [Windows and Linux](INSTALL.md). The [release checklist](RELEASE.md) describes the build record.
