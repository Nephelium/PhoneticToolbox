"""Publish only the eight approved M10 default packs to the active web frontend."""
import argparse
import hashlib
import json
import shlex
import sys
import urllib.request
from pathlib import Path

NAMES = [f'{model}/{kind}.json' for model in ('JD2','JD2-2D','W02','W02-2D') for kind in ('ipa','pinyin')]
PUBLIC = 'https://www.phonetictoolbox.com/app/vocal-tract/'
LOCAL = Path(__file__).resolve().parents[1]/'frontend/public/vocal-tract/factory'

# Locate live static roots through actual API process arguments. Print paths only.
DISCOVER = """
from pathlib import Path
import json
roots=set()
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args=(proc/'cmdline').read_bytes().decode().split(chr(0))
        if 'ptb_api.server' in args and '--frontend' in args:
            path=Path(args[args.index('--frontend')+1])
            roots.add(str(((proc/'cwd')/path).resolve()))
    except (OSError,UnicodeError,IndexError):pass
print(json.dumps(sorted(roots)))
"""

INSTALL = """
import ctypes, hashlib, json, os, sys, tempfile
from pathlib import Path
spec=json.load(sys.stdin)
frontend=Path(spec['frontend']).resolve(strict=True)
if not frontend.is_relative_to('/srv/ptb-staging/releases'):
    raise ValueError('Unexpected static directory')
parent=frontend/'vocal-tract'
if parent.resolve(strict=True)!=parent or not (parent/'index.html').is_file():
    raise ValueError('Expected vocal-tract frontend missing')
if hashlib.sha256((parent/'default-presets.json').read_bytes()).hexdigest()!=spec['witness']:
    raise ValueError('Static directory differs from website')
dest=parent/'factory'
if dest.is_symlink():raise ValueError('Unexpected factory symlink')
expected={f'{s}/{k}.json' for s in ('JD2','JD2-2D','W02','W02-2D') for k in ('ipa','pinyin')}
models={s.split('/')[0] for s in expected}
files=spec['files']
if set(files)!=expected:raise ValueError('Expected exactly eight packs')
def check_tree(path):
    for f in path.rglob('*'):
        name=f.relative_to(path).as_posix()
        if f.is_symlink() or not ((f.is_file() and name in expected) or (f.is_dir() and name in models)):
            raise ValueError('Unexpected existing entry: '+name)
def clean_stage(path):
    check_tree(path)
    for name in expected:(path/name).unlink(missing_ok=True)
    for name in models:
        if (path/name).exists():(path/name).rmdir()
    path.rmdir()
if dest.exists():check_tree(dest)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
before={name:digest(dest/name) for name in sorted(expected)}
if spec['apply'] and before!=spec['hashes']:
    if before!=spec['expected_before']:raise ValueError('Pack set changed since preflight')
    temp=Path(tempfile.mkdtemp(prefix='.factory-',dir=parent))
    try:
        for name,value in files.items():
            model,kind=name.split('/')
            data=value.encode('utf8');pack=json.loads(data)
            if pack['speaker']!=model or pack['format']!='phonetic-toolbox-vocal-presets' or hashlib.sha256(data).hexdigest()!=spec['hashes'][name]:
                raise ValueError('Invalid published pack')
            file=temp/name;file.parent.mkdir(exist_ok=True);file.write_bytes(data)
            file.chmod(0o644);file.parent.chmod(0o755)
        temp.chmod(0o755)
        if dest.exists():
            swap=ctypes.CDLL(None,use_errno=True).renameat2
            if swap(-100,os.fsencode(temp),-100,os.fsencode(dest),2)!=0:raise OSError(ctypes.get_errno(),'atomic exchange failed')
        else:temp.rename(dest)
    finally:
        if temp.exists():clean_stage(temp)
print(json.dumps({name:digest(dest/name) for name in sorted(expected)}))
"""


def main():
    import paramiko
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True)
    parser.add_argument('--user',required=True)
    parser.add_argument('--frontend')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    files={name:(LOCAL/name).read_bytes().decode('utf8') for name in NAMES}
    hashes={name:hashlib.sha256(value.encode()).hexdigest() for name,value in files.items()}
    password=sys.stdin.readline().rstrip('\r\n')
    client=paramiko.SSHClient()
    client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    with client:
        client.connect(args.host,username=args.user,password=password,allow_agent=False,look_for_keys=False,timeout=15)
        def run(script,body=None):
            command=('sudo -n ' if body is not None else '')+'python3 -c '+shlex.quote(script)
            stdin,stdout,stderr=client.exec_command(command,timeout=35)
            if body is not None:stdin.write(json.dumps(body));stdin.flush()
            stdin.channel.shutdown_write()
            data=stdout.read()
            if stdout.channel.recv_exit_status():raise RuntimeError(stderr.read().decode()[-1500:])
            return json.loads(data)
        roots=run(DISCOVER)
        print('Active web static roots:',roots)
        root=args.frontend or (roots[0] if len(roots)==1 else None)
        if root not in roots:raise SystemExit('Select one of the active frontend roots with --frontend')
        def fetched(path):
            req=urllib.request.Request(PUBLIC+path,headers={'Cache-Control':'no-cache'})
            with urllib.request.urlopen(req,timeout=20) as response:return response.read(8_000_001)
        spec={'frontend':root,'witness':hashlib.sha256(fetched('default-presets.json')).hexdigest(),
              'files':files,'hashes':hashes,'apply':False}
        before=run(INSTALL,spec)
        print('Files requiring refresh:',[n for n in NAMES if before[n]!=hashes[n]])
        if args.apply:
            installed=run(INSTALL,{**spec,'apply':True,'expected_before':before})
            if installed!=hashes:raise RuntimeError('Remote digest mismatch')
            for name in NAMES:
                if hashlib.sha256(fetched('factory/'+name)).hexdigest()!=hashes[name]:raise RuntimeError('HTTPS digest mismatch: '+name)
            print('Verified all eight public HTTPS files against the local SHA-256 digests.')
if __name__=='__main__':
    main()
