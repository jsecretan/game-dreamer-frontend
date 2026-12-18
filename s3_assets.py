"""S3 + CloudFront key-art uploader for Game Dreamer Frontend.

Uses `boto3` when available and transparently falls back to the `aws` CLI (`aws s3 cp`) so the
server stays dependency-light on plain system Python. Designed for modern CloudFront Origin Access
Control (OAC) buckets with Bucket Owner Enforced (no object ACLs sent by default).
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    import boto3  # type: ignore
except ImportError:
    boto3 = None


class S3AssetStore:
    def __init__(self, bucket, cloudfront_url, prefix='game-dreamer/images', region=None, profile=None):
        self.bucket = (bucket or '').strip()
        self.cloudfront_url = (cloudfront_url or '').strip().rstrip('/')
        self.prefix = (prefix or 'game-dreamer/images').strip('/')
        self.region = (region or '').strip() or None
        self.profile = (profile or '').strip() or None
        if not self.bucket:
            raise ValueError('S3 bucket name is required when S3 storage is enabled.')
        if not self.cloudfront_url:
            raise ValueError('CloudFront base URL (--cloudfront-url / CLOUDFRONT_URL) is required with --s3-bucket.')
        if not self.cloudfront_url.startswith(('http://', 'https://')):
            self.cloudfront_url = 'https://' + self.cloudfront_url

        self._client = None
        self._aws_bin = None
        if boto3 is not None:
            session_kw = {}
            if self.profile:
                session_kw['profile_name'] = self.profile
            if self.region:
                session_kw['region_name'] = self.region
            self._client = boto3.Session(**session_kw).client('s3')
            self.backend = 'boto3'
        else:
            self._aws_bin = shutil.which('aws')
            if not self._aws_bin:
                raise RuntimeError('Neither boto3 nor the `aws` CLI is available for S3 uploads.')
            self.backend = 'aws-cli'

    def object_key(self, session_id, round_number, slot, ext='webp'):
        rel = f'{session_id}/{round_number}-{slot}.{ext}'
        return f'{self.prefix}/{rel}' if self.prefix else rel

    def public_url_for(self, key):
        return f'{self.cloudfront_url}/{key.lstrip("/")}'

    def upload_image(self, data, session_id, round_number, slot, ext='webp', content_type='image/webp'):
        """Upload image bytes to S3 and return the public CloudFront HTTPS URL."""
        key = self.object_key(session_id, round_number, slot, ext)
        cache_control = 'public, max-age=31536000, immutable'

        if self._client is not None:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                CacheControl=cache_control,
            )
            return self.public_url_for(key)

        with tempfile.NamedTemporaryFile(suffix='.' + ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                self._aws_bin, 's3', 'cp', str(tmp_path), f's3://{self.bucket}/{key}',
                '--content-type', content_type,
                '--cache-control', cache_control,
                '--only-show-errors',
            ]
            if self.region:
                cmd += ['--region', self.region]
            if self.profile:
                cmd += ['--profile', self.profile]
            env = os.environ.copy()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or f'exit {proc.returncode}').strip()
                raise RuntimeError(f'S3 upload failed: {err[:300]}')
            return self.public_url_for(key)
        finally:
            tmp_path.unlink(missing_ok=True)
