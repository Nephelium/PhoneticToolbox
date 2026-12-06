"""Local-only fixed BigVGAN component endpoints, no client filesystem paths."""
from fastapi import APIRouter, Depends, HTTPException
from .models import WireModel
from typing import Literal


class ModelDownload(WireModel):
    kind:Literal['vocoder','amplitude_pipeline']='vocoder'


def component_failure_code(exc):
    from urllib.error import HTTPError, URLError
    import ssl
    import errno
    import subprocess
    if isinstance(exc, HTTPError):
        return {403: 'm09_download_forbidden', 404: 'm09_download_not_found', 429: 'm09_download_rate_limited'}.get(exc.code, 'm09_download_server_error')
    if isinstance(exc, (ssl.SSLError, ssl.CertificateError)) or isinstance(exc, URLError) and isinstance(exc.reason, (ssl.SSLError, ssl.CertificateError)):
        return 'm09_download_tls'
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) or isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError):
        return 'm09_download_timeout'
    if isinstance(exc, URLError):
        return 'm09_download_network'
    if isinstance(exc, PermissionError):
        return 'm09_component_permission'
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return 'm11_component_disk_full'
    code = getattr(exc, 'code', None) or str(exc)
    return code if isinstance(code, str) and code.startswith(('m09_vocoder_', 'm09_shared_', 'm11_')) and len(code) < 80 else 'm09_vocoder_download_failed'


def component_router(mode, identity, mutation):
    router = APIRouter()
    @router.get('/spec2wav/vocoder', operation_id='local_vocoder_status')
    def status(owner=Depends(identity)):
        if mode != 'local':
            raise HTTPException(404, 'unavailable')
        from ptb_worker.vocoder_components import status
        return status()
    @router.post('/spec2wav/vocoder/download', operation_id='download_local_vocoder')
    def download(body:ModelDownload|None=None,owner=Depends(mutation)):
        if mode != 'local':
            raise HTTPException(404, 'unavailable')
        from ptb_worker.vocoder_components import install
        try:
            if body and body.kind=='amplitude_pipeline':
                from ptb_worker.cascade_components import install as install_cascade
                install_cascade()
                from ptb_worker.vocoder_components import status
                return status()
            return install()
        except Exception as exc:
            raise HTTPException(422, component_failure_code(exc)) from None
    return router
