"""Update the authorized collector only, preserving current configuration and state."""
from pathlib import Path
import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import uuid

HERE = Path(__file__).resolve().parent
REMOTE = r'''
from pathlib import Path
import fcntl,hashlib,json,os,subprocess
collector=Path('/opt/phonetictoolbox-website-stats/collect_stats.py')
state=Path('/var/lib/phonetictoolbox-website-stats/state.json')
root=Path('/var/www/phonetictoolbox-coming-soon')
public=root/'site-stats.json';history=root/'site-stats-history.json'
sha=lambda data:hashlib.sha256(data).hexdigest()
assert sha(collector.read_bytes())==PAYLOAD['expected_sha256'],'Collector changed after review'
source=PAYLOAD['source'].encode();compile(source,str(collector),'exec')
protected=[*Path('/etc/nginx/conf.d').glob('*.conf'),root/'index.html',root/'en/index.html',root/'ja/index.html',root/'papers/catalog.json',root/'releases/windows-x64/stable/latest.json',root/'releases/windows-x64/preview/latest.json',Path('/etc/systemd/system/ptb-website-stats.service'),Path('/etc/systemd/system/ptb-website-stats.timer')]
before={str(p):sha(p.read_bytes()) for p in protected if p.is_file()}
pid=subprocess.check_output(['systemctl','show','ptb-feedback.service','--property=MainPID','--value'],text=True).strip()
backup=Path('/var/backups/phonetictoolbox-website')/PAYLOAD['operation']
backup.mkdir(mode=0o700)
def atomic(path,data,mode):
 temp=path.with_name(path.name+'.'+PAYLOAD['operation']+'.tmp')
 temp.write_bytes(data);os.chmod(temp,mode);os.replace(temp,path)
with state.with_suffix('.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 originals={p:p.read_bytes() for p in (collector,state,public,history)}
 for p,data in originals.items():
  dest=backup/p.name;dest.write_bytes(data);os.chmod(dest,0o600)
 assert sha(collector.read_bytes())==PAYLOAD['expected_sha256']
 atomic(collector,source,0o644)
try:
 subprocess.run(['/usr/bin/python3',str(collector)],check=True,capture_output=True,text=True,timeout=90)
 current=json.loads(public.read_text())
 assert current['downloads'].get('untimed') is not None,'No successful GitHub download snapshot'
 assert before=={str(p):sha(p.read_bytes()) for p in protected if p.is_file()}
 assert subprocess.check_output(['systemctl','show','ptb-feedback.service','--property=MainPID','--value'],text=True).strip()==pid
 assert subprocess.check_output(['systemctl','is-active','ptb-website-stats.timer'],text=True).strip()=='active'
except Exception:
 with state.with_suffix('.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for p,data in originals.items():atomic(p,data,0o644 if p in (collector,public,history) else 0o600)
 raise
receipt={'success':True,'collector_sha256':sha(source),'backup':str(backup),'downloads':current['downloads'],'configuration_and_static_pages_unchanged':True,'feedback_pid_unchanged':True,'timer_active':True}
(backup/'receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssh-helper', type=Path)
    parser.add_argument('--expected-collector-sha256', required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    source = (HERE/'collect_stats.py').read_text('utf-8')
    ast.parse(source)
    if not args.apply:
        print(json.dumps({'apply': False, 'collector_sha256': hashlib.sha256(source.encode()).hexdigest(),
                          'configuration_changes': False}))
        return
    assert args.ssh_helper and args.ssh_helper.is_file()
    sys.path.insert(0, str(args.ssh_helper.parent))
    spec = importlib.util.spec_from_file_location('private_ssh', args.ssh_helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    operation = 'download-stats-'+uuid.uuid4().hex
    payload = {'source': source, 'expected_sha256': args.expected_collector_sha256, 'operation': operation}
    with helper.connect() as client:
        stdin, stdout, stderr = client.exec_command('sudo -n python3 -', timeout=120)
        stdin.write('PAYLOAD='+repr(payload)+'\n'+REMOTE)
        stdin.flush()
        stdin.channel.shutdown_write()
        result, error = stdout.read().decode(), stderr.read().decode()
        if stdout.channel.recv_exit_status():
            raise RuntimeError(error)
    receipt = json.loads(result)
    out = HERE.parents[1]/'output/validation/website'/operation
    out.mkdir(parents=True)
    (out/'deployment.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps({'out': str(out), **receipt}, ensure_ascii=False))


if __name__ == '__main__':
    main()
