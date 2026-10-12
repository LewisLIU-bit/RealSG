"""Explicit, bounded recovery of saved transient upstream stream failures.

This workspace adapter leaves the frozen production source and request prompt,
model, budget, images and shared-cache fingerprint unchanged. The existing API
implementation archives a failed response and records any non-stream recovery.
Successful responses, refusals, authentication failures and malformed content
are never eligible for replacement here.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path('/home/lewisliu/PartAware-SG')
sys.path.insert(0, str(REPO/'scannet/script'))
import vision_api

_original_transport_failed = vision_api.transport_failed
TRANSIENT_STREAM_CODES = frozenset({'upstream_http2_stream_error', 'upstream_error'})


def saved_transient_stream_failure(record):
    if _original_transport_failed(record):
        return True
    response = record.get('response', {})
    error = response.get('error') or {}
    if (record.get('request_settings', {}).get('stream') is not True
            or response.get('status') != 'failed'
            or not isinstance(error, dict)):
        return False
    error_type, error_code = error.get('type'), error.get('code')
    # The relay has emitted both a precise upstream HTTP/2 code and a generic
    # upstream_error with no code. Both are upstream transport failures; auth,
    # permission and quota errors use different types/codes and remain blocked.
    return ((error_type == 'upstream_error'
             and (error_code is None or error_code in TRANSIENT_STREAM_CODES))
            or (error_type is None and error_code in TRANSIENT_STREAM_CODES))


def install_recovery_adapter():
    vision_api.transport_failed = saved_transient_stream_failure


MAX_FAILED_ATTEMPTS_PER_FRAME = 3
NONRETRYABLE_EXCEPTION_NAMES = frozenset({
    'AuthenticationError', 'PermissionDeniedError', 'BadRequestError',
    'UnprocessableEntityError', 'NotFoundError', 'RateLimitError',
    'InsufficientQuotaError'
})


def exception_is_retryable(error):
    """Allow only explicit transient transport/server failures.

    Unknown SDK and HTTP exceptions fail closed; auth, permission, malformed
    request, rate-limit and quota failures never trigger another paid request.
    """
    if type(error).__name__ in NONRETRYABLE_EXCEPTION_NAMES:
        return False
    status = getattr(error, 'status_code', None)
    if status in (400, 401, 403, 404, 422, 429):
        return False
    if status in (408, 425, 500, 502, 503, 504):
        return True
    return type(error).__name__ in {
        'APITimeoutError', 'APIConnectionError', 'TimeoutError', 'TimeoutException',
        'ConnectTimeout', 'ReadTimeout', 'WriteTimeout', 'PoolTimeout',
        'ConnectError', 'RemoteProtocolError'
    }


def failed_attempt_count(cache_scene, frame_id):
    """Count distinct failed raw responses plus thrown request attempts.

    Successful/recovered raw files do not consume retry budget. Raw-response
    hashes deduplicate the still-current failed file when it was already
    archived by an earlier recovery attempt.
    """
    cache_scene = Path(cache_scene)
    raw = cache_scene/'vlm_responses'/f'{frame_id}.json'
    failed = cache_scene/'vlm_failed_responses'
    failed_hashes = set()
    if failed.is_dir():
        for path in failed.glob(f'{frame_id}_*.json'):
            failed_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    if raw.is_file():
        record = json.loads(raw.read_text())
        if saved_transient_stream_failure(record):
            failed_hashes.add(hashlib.sha256(raw.read_bytes()).hexdigest())
    attempts = cache_scene/'vlm_transport_attempts'/f'{frame_id}.json'
    exception_count = 0
    if attempts.is_file():
        record = json.loads(attempts.read_text())
        exceptions=[item for item in record.get('attempts', [])
                    if item.get('outcome') == 'request_exception']
        exception_count=len(exceptions)
    return len(failed_hashes) + exception_count


def inspect_frame_before_request(cache_scene, frame_id, settings, fingerprint):
    """Return cache state or refuse when a frame exhausted bounded attempts."""
    cache_scene = Path(cache_scene)
    raw = cache_scene/'vlm_responses'/f'{frame_id}.json'
    if raw.is_file():
        record = json.loads(raw.read_text())
        vision_api.validate_cached_request(record, settings, fingerprint)
        try:
            vision_api.parse_response(record['response'], settings.protocol)
        except ValueError:
            if not saved_transient_stream_failure(record):
                raise RuntimeError('Saved failure is not an explicitly recoverable transient stream error')
            outcome = 'retry_saved_transient_response'
        else:
            return dict(frame=frame_id, state='cached_success', failed_attempts=0, request_allowed=False)
    else:
        outcome = 'request_missing_frame'
    attempts = failed_attempt_count(cache_scene, frame_id)
    attempts_path=cache_scene/'vlm_transport_attempts'/f'{frame_id}.json'
    if attempts >= MAX_FAILED_ATTEMPTS_PER_FRAME:
        raise RuntimeError('Transient retry budget exhausted for frame '+frame_id)
    if attempts_path.is_file():
        saved=json.loads(attempts_path.read_text()).get('attempts',[])
        last=next((item for item in reversed(saved)
                   if item.get('outcome')=='request_exception'),None)
        if last is not None and not last.get('retryable',False):
            raise RuntimeError('Saved request exception is not eligible for automatic retry')
    return dict(frame=frame_id, state=outcome, failed_attempts=attempts,
                maximum=MAX_FAILED_ATTEMPTS_PER_FRAME, request_allowed=True)


def install_transport_attempt_audit(manifest, cache_root):
    """Persist only exception class/hash metadata for API requests that raise."""
    from qwen_tools.manifest_io import load_manifest_images
    dataset, scene_id, frames = load_manifest_images(manifest)
    cache_scene = Path(cache_root).expanduser().resolve()/dataset/scene_id
    identities = {}
    for frame in frames:
        raw_path = frame['image_path']
        digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        identities.setdefault(digest, []).append(str(frame['frame_id']))
    original_request = vision_api.request_image

    def audited_request(client, settings, image_bytes, image_format):
        digest = hashlib.sha256(image_bytes).hexdigest()
        matching=identities.get(digest,[])
        if len(matching)!=1:
            raise RuntimeError('Image must match exactly one registered manifest frame; no request dispatched')
        inspect_frame_before_request(cache_scene,matching[0],settings,
                                     vision_api.request_fingerprint(settings))
        try:
            return original_request(client, settings, image_bytes, image_format)
        except Exception as error:
            for frame_id in identities.get(digest, ['unknown']):
                path = cache_scene/'vlm_transport_attempts'/f'{frame_id}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                prior = json.loads(path.read_text()) if path.is_file() else {
                    'scene': scene_id, 'frame_id': frame_id, 'image_sha256': digest,
                    'attempts': []}
                if prior.get('image_sha256') != digest:
                    raise ValueError('Transport audit frame image identity changed') from None
                prior['attempts'].append(dict(
                    outcome='request_exception',
                    exception_class=type(error).__name__,
                    retryable=exception_is_retryable(error),
                    request_fingerprint=vision_api.request_fingerprint(settings),
                    protocol=settings.protocol, stream=settings.stream,
                    occurred_at_utc=datetime.now(timezone.utc).isoformat(),
                    billing='unknown'))
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(prior, indent=2)+'\n')
                temporary.replace(path)
            raise

    vision_api.request_image = audited_request


if __name__ == '__main__':
    install_recovery_adapter()
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--cache-root', required=True)
    args, _ = parser.parse_known_args()
    install_transport_attempt_audit(args.manifest, args.cache_root)
    vision_api.main()
