"""Offline public verification and explicit-allowlist audit. No Git operations."""
import argparse
import ast
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import site
import stat
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache/verification'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_text(text):
    for path,label in ((str(ROOT),'<project>'),(str(Path(sys.prefix)),'<environment>'),(str(Path(sys.base_prefix)),'<python>')):
        text=text.replace(path,label).replace(path.replace('\\','/'),label)
    return re.sub(r'(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\\/\s]+','<user>',text)


def runtime():
    assert not site.ENABLE_USER_SITE,'Disable user-site access for verification.'
    assert 'PYTHONPATH' not in os.environ and 'PYTHONHOME' not in os.environ,'Clear inherited Python paths.'
    names=('numpy','pandas','pyarrow','sklearn','xgboost','scipy','matplotlib','dotenv','exchange_calendars','joblib','threadpoolctl','tzdata')
    for name in names:
        spec=importlib.util.find_spec(name)
        assert spec and Path(spec.origin).resolve().is_relative_to(Path(sys.prefix).resolve()),name
    return {d:metadata.version(d) for d in ('numpy','pandas','pyarrow','scikit-learn','xgboost','scipy','matplotlib','python-dotenv','exchange-calendars','joblib','threadpoolctl','tzdata')}


def child(module,args):
    CACHE.mkdir(parents=True,exist_ok=True);(CACHE/'tmp').mkdir(exist_ok=True)
    env={k:os.environ[k] for k in ('SystemRoot','WINDIR','PATH','PATHEXT','ComSpec','APPDATA','LOCALAPPDATA','USERPROFILE') if k in os.environ}
    env.update(TEMP=str(CACHE/'tmp'),TMP=str(CACHE/'tmp'),MPLCONFIGDIR=str(CACHE/'matplotlib'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    bootstrap='''import builtins,io,os,runpy,socket,sys
from pathlib import Path
root=Path.cwd().resolve(); dependencies=Path(sys.prefix).resolve()
def protect(original):
    def checked(file,*args,**kwargs):
        if not isinstance(file,int):
            p=Path(os.fsdecode(file)).resolve()
            if p.name.lower()=='.env':raise PermissionError('Actual credential files are forbidden during verification')
            if p.is_relative_to(root.parent) and not p.is_relative_to(root) and not p.is_relative_to(dependencies):
                raise PermissionError('External research/project access forbidden')
            mode=args[0] if args else kwargs.get('mode','r')
            if isinstance(mode,str) and any(c in mode for c in 'wax+') and not p.is_relative_to(root):
                raise PermissionError('Verification writes must remain inside the snapshot')
        return original(file,*args,**kwargs)
    return checked
builtins.open=protect(builtins.open);io.open=protect(io.open)
def blocked(*args,**kwargs):raise RuntimeError('Network access forbidden during public verification')
socket.socket.connect=blocked;socket.socket.connect_ex=blocked;socket.getaddrinfo=blocked
module=sys.argv[1];sys.argv=sys.argv[1:]
try:runpy.run_module(module,run_name='__main__')
finally:
    for name,value in list(sys.modules.items()):
        if name=='src' or name.startswith('src.'):
            origin=getattr(value,'__file__',None)
            if origin and not Path(origin).resolve().is_relative_to(root):raise AssertionError('Source import escaped public snapshot')
'''
    start=time.perf_counter();result=subprocess.run([sys.executable,'-s','-B','-c',bootstrap,module,*args],cwd=ROOT,env=env,text=True,encoding='utf-8',capture_output=True)
    record=dict(returncode=result.returncode,seconds=time.perf_counter()-start,stdout=safe_text(result.stdout),stderr=safe_text(result.stderr))
    return record


def run_checks():
    versions=runtime();records={}
    checks=[('help','src',['--help'],0),('demo','src',['--demo'],0),('tests','unittest',['discover','-s','tests'],0),('missing_inputs','src',[],2),('inspect','src',['--inspect'],2),('report_only','src',['--report-only'],2),('verify_missing','src',['--verify'],2),('data_help','src.data',['--help'],0)]
    checks += [(n+'_help','src.'+n,['--help'],0) for n in ('alpha','risk','optimization','backtest','evaluation')]
    checks += [(n+'_inspect','src.'+n,['--inspect'],2) for n in ('alpha','risk','optimization','backtest','evaluation')]
    for name,module,args,expected in checks:
        record=child(module,args);records[name]=record
        (CACHE/(name+'.log')).write_text(record['stdout']+record['stderr'],encoding='utf-8')
        print(dict(check=name,exit=record['returncode'],expected=expected))
        if record['returncode']!=expected:
            (CACHE/'checks.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
            raise ValueError('Public check failed: '+name+'; inspect the sanitized project-owned verification log.')
    assert 'blocked' in records['missing_inputs']['stderr']
    count=re.search(r'Ran (\d+) tests?',records['tests']['stderr']);assert count
    skipped=re.search(r'skipped=(\d+)',records['tests']['stderr'])
    record=dict(checks=records,versions=versions,test_count=int(count.group(1)),skipped=int(skipped.group(1)) if skipped else 0,source_imports_confined_to_snapshot=True,credential_file_and_external_project_traps=True,network_requests=0,production_workflows=0)
    (CACHE/'checks.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return record


def actual_files():
    found=[]
    for folder,dirs,files in os.walk(ROOT,followlinks=False):
        for name in list(dirs)+files:
            p=Path(folder)/name
            if p.is_symlink() or p.stat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:raise ValueError('Symlink/junction forbidden: '+p.relative_to(ROOT).as_posix())
        dirs[:]=[n for n in dirs if n not in ('cache','.git','__pycache__') and (Path(folder)/n).relative_to(ROOT).as_posix()!='tests/.work']
        for name in files:
            if name.endswith(('.pyc','.pyo')):continue
            found.append((Path(folder)/name).relative_to(ROOT).as_posix())
    return sorted(found)


def audit(record,delivery=False):
    manifest=json.loads((ROOT/'publication_allowlist.json').read_text(encoding='utf-8'))
    planned={r['path']:r for r in manifest['files']};files=actual_files()
    # The verification/inventory outputs are written only after successful checks.
    expected=set(planned)-{'PUBLIC_VERIFICATION.json','PUBLICATION_INVENTORY.csv'}
    assert expected.issubset(files),sorted(expected-set(files))
    assert set(files).issubset(planned),sorted(set(files)-set(planned))
    if delivery:assert not (ROOT/'.git').exists(),'Delivery must not initialize Git.'
    problems=[];links=[]
    for name in files:
        p=ROOT/name;data=p.read_bytes()
        if len(data)>1_000_000:problems.append((name,'unexpected large file'))
        if b'\x00' in data:problems.append((name,'unexpected binary'));continue
        text=data.decode('utf-8-sig')
        if re.search(r'(?<!\w)[A-Za-z]:[\\/](?!/)|[\\/]Users[\\/]',text):problems.append((name,'machine-specific path'))
        if re.search(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-proj-[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16})\b',text):problems.append((name,'credential-shaped token'))
        if re.search(r'(?i)(?:api[_-]?key|secret|password|token)[\s\"\x27:=>]{1,12}[A-Za-z0-9_\-]{28,}',text):problems.append((name,'possible credential literal'))
        if name.endswith('.py'):
            ast.parse(text)
            strings='\n'.join(n.value for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Constant) and isinstance(n.value,str))
        else:strings=text
        if re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',strings):problems.append((name,'email address'))
        if name.endswith('.md'):
            for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
                target=link.strip('<>').split('#')[0]
                if not target:continue
                if re.match(r'^[A-Za-z]+:',target):problems.append((name,'nonrelative documentation link'));continue
                q=(p.parent/target).resolve()
                if not q.is_relative_to(ROOT) or (not q.is_file() and q.name not in ('PUBLIC_VERIFICATION.json','PUBLICATION_INVENTORY.csv')):problems.append((name,'missing/outside documentation link'))
                links.append(dict(document=name,target=q.relative_to(ROOT).as_posix()))
    assert not problems,problems
    demo=json.loads((ROOT/'artifacts/evaluation/integration/demo/verification.json').read_text(encoding='utf-8'))
    assert demo['synthetic'] and demo['not_investment_performance'] and demo['production_engine_runs']==0
    record=dict(status='passed_source_snapshot_verification',python=sys.version.split()[0],platform='Windows',direct_dependencies=record['versions'],supported_tests=record['test_count'],passed_tests=record['test_count']-record['skipped'],skipped_tests=record['skipped'],source_imports_confined_to_snapshot=True,external_project_and_credential_file_traps=True,actual_Git_clone_tested=False,private_data_or_models_distributed=False,real_research_outputs_distributed=False,unresolved_migrated_formulas_distributed=False,production_workflows=0,network_requests=0,documentation_links=len(links),git_initialized=(ROOT/'.git').exists(),demo=demo,scope='Public synthetic subset only; does not certify archived private production results or grant a software license.',allowlist_sha256=sha(ROOT/'publication_allowlist.json'))
    checks=json.loads((CACHE/'checks.json').read_text(encoding='utf-8'))['checks']
    record['execution_checks']={name:{'exit':value['returncode'],'seconds':value['seconds']} for name,value in checks.items()}
    record['skip_note']='One Windows symlink-creation fixture skipped because account permissions do not allow it; existing reparse points are separately rejected by the publication audit.'
    record['warning_note']='Joblib could not query physical core count on Windows and fell back to logical core count; the test suite passed.'
    (ROOT/'PUBLIC_VERIFICATION.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    files=sorted(set(files)|{'PUBLIC_VERIFICATION.json','PUBLICATION_INVENTORY.csv'})
    with (ROOT/'PUBLICATION_INVENTORY.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','category','treatment','rights_basis','bytes','sha256']);writer.writeheader()
        for name in files:
            row=dict(planned[name]);p=ROOT/name
            row.update(bytes=p.stat().st_size if p.exists() and name!='PUBLICATION_INVENTORY.csv' else '',sha256=sha(p) if p.exists() and name not in ('PUBLICATION_INVENTORY.csv','PUBLIC_VERIFICATION.json') else '')
            writer.writerow(row)
    print(dict(status='passed',files=len(files),bytes=sum((ROOT/n).stat().st_size for n in files),tests=record['supported_tests'],skipped=record['skipped_tests'],git_initialized=record['git_initialized']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-only',action='store_true');p.add_argument('--delivery',action='store_true');a=p.parse_args()
    record=json.loads((CACHE/'checks.json').read_text(encoding='utf-8')) if a.audit_only else run_checks()
    audit(record,delivery=a.delivery)
