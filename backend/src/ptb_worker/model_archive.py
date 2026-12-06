"""Read pinned model members without downloading a second Python environment."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import urllib.request
import urllib.parse
from uuid import uuid4
import zipfile

from .mfa.components import NoRedirect, atomic_json, digest, no_links, safe_name


class RangeArchive(io.RawIOBase):
    def __init__(self, release):
        parsed=urllib.parse.urlsplit(release['url'])
        if parsed.scheme!='https' or parsed.hostname!=release['trusted_host'] or parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError('m11_download_source_rejected')
        self.url=release['url'];self.size=release['download_bytes'];self.position=0
        self.opener=urllib.request.build_opener(NoRedirect)
        self.cache=b'';self.cache_start=0

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self, offset, whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=position<=self.size:raise ValueError('m11_download_size_mismatch')
        self.position=position
        return position

    def read(self, size=-1):
        size=self.size-self.position if size<0 else min(size,self.size-self.position)
        if size>32_000_000:raise ValueError('m11_component_budget')
        if not size:return b''
        start=self.position
        if not (self.cache_start<=start and start+size<=self.cache_start+len(self.cache)):
            end=min(self.size-1,start+max(size,1024*1024)-1)
            request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with self.opener.open(request,timeout=30) as response:
                if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                    raise ValueError('m11_download_resume_rejected')
                raw=response.read(end-start+2)
                if len(raw)!=end-start+1:raise ValueError('m11_download_incomplete')
            self.cache_start=start;self.cache=raw
        result=self.cache[start-self.cache_start:start-self.cache_start+size]
        self.position+=len(result)
        return result


def install_model(release, root, python, *, progress, check):
    """Authenticate the manifest and each model member before registration."""
    root=Path(root);no_links(root)
    cached=root/'downloads'/(release['sha256']+'.part')
    no_links(cached)
    source=cached if cached.is_file() and cached.stat().st_size==release['download_bytes'] and digest(cached)==release['sha256'] else RangeArchive(release)
    with zipfile.ZipFile(source) as archive:
        info=archive.getinfo('component-manifest.json')
        if info.file_size>32_000_000:raise ValueError('m11_component_budget')
        raw=archive.read(info)
        if hashlib.sha256(raw).hexdigest()!=release['manifest_sha256']:raise ValueError('m09_vocoder_invalid')
        manifest=json.loads(raw)
        if manifest['id']!=release['id']:raise ValueError('m09_vocoder_invalid')
        rows=[row for row in manifest['files'] if row['path'].startswith('model/')]
        if not rows:raise ValueError('m09_vocoder_invalid')
        root.mkdir(parents=True,exist_ok=True)
        total=sum(row['bytes'] for row in rows)
        if shutil.disk_usage(root).free<total+64_000_000:raise ValueError('m11_component_disk_full')
        target=root/'versions'/('model-'+uuid4().hex[:16]);no_links(target);target.mkdir(parents=True)
        done=0
        for row in rows:
            name=str(safe_name(row['path']));member=archive.getinfo(name)
            if member.file_size!=row['bytes']:raise ValueError('m11_archive_manifest_mismatch')
            destination=target/name;no_links(destination);destination.parent.mkdir(parents=True,exist_ok=True)
            count=0;sha=hashlib.sha256()
            with archive.open(member) as source_file,destination.open('xb') as output:
                while block:=source_file.read(1024*1024):
                    count+=len(block)
                    if count>row['bytes']:raise ValueError('m11_component_budget')
                    sha.update(block);output.write(block);progress('downloading',done+count,total)
            if count!=row['bytes'] or sha.hexdigest()!=row['sha256']:raise ValueError('m11_file_hash_mismatch')
            done+=count
        (target/'component-manifest.json').write_bytes(raw)
        progress('checking')
        receipt=check(target,python)
        atomic_json(root/'current.json',dict(schema='ptb-vocoder-model/2',id=release['id'],path=str(target),receipt=receipt))
        return target
