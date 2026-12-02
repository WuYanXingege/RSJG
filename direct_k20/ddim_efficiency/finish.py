"""Wait for the fixed run, write result interpretation, and archive light outputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/research/direct_k20_ddim_efficiency_20261202'
RUN=ROOT.parent/'RSJG_EBJD_assets/experiments/direct_k20_ddim_efficiency_20261202'
BRANCH='experiment/direct-k20-ddim-efficiency-20261202'


def call(args,check=True):
    p=subprocess.run(args,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(p.stdout,flush=True)
    if check and p.returncode:raise RuntimeError(f'failed ({p.returncode}): {args}')
    return p


def rows(name):
    with (DOC/name).open() as f:return list(csv.DictReader(f))


def explain():
    summary=rows('SUMMARY.csv');timing=rows('LATENCY_SUMMARY.csv')
    lines=['','## 精度与时延的实际变化','']
    for fold,label in [('ETHUCY_equal_fold','ETH/UCY 五折等权'),('sdd','SDD')]:
        subset={int(r['steps']):r for r in summary if r['fold']==fold and r['group']=='all'}
        unit='cm' if fold!='sdd' else 'px';factor=100 if unit=='cm' else 1
        lines += [f'### {label}','','| 步数 | ΔJADE ('+unit+') | ΔminADE ('+unit+') | ΔJFDE | ΔminFDE |',
                  '|---:|---:|---:|---:|---:|']
        for step in (5,10,20,40):
            r=subset[step]
            lines.append(f"| {step} | {factor*float(r['delta_JADE']):+.6f} | "
                         f"{factor*float(r['delta_minADE']):+.6f} | {float(r['delta_JFDE']):.6f} | "
                         f"{float(r['delta_minFDE']):.6f} |")
    lines+=['','### 同设备计时','','下列为固定分层计时样本的端到端均值；按窗口重复 5 次。','',
            '| 折 | B 20步 (ms) | 学生5步 | 学生10步 | 学生20步 | 学生40步 |',
            '|---|---:|---:|---:|---:|---:|']
    for fold in ('eth','hotel','univ','zara1','zara2','sdd'):
        rs={(r['model'],int(r['steps'])):r for r in timing if r['fold']==fold and r['group']=='sample_all'}
        lines.append('| '+fold+' | '+' | '.join(f"{float(rs[k]['mean_ms']):.3f}" for k in
            [('B',20),('Direct-K20',5),('Direct-K20',10),('Direct-K20',20),('Direct-K20',40)])+' |')
    lines+=['','### 参数量','','| 折 | 学生可训练参数 | 学生完整部署 | B完整部署 |',
            '|---|---:|---:|---:|']
    parameters=rows('PARAMETERS.csv')
    for fold in ('eth','hotel','univ','zara1','zara2','sdd'):
        rs={r['component']:r for r in parameters if r['fold']==fold}
        lines.append('| '+fold+' | '+' | '.join(f"{int(rs[k]['parameters']):,}" for k in
            ['student','deployed_Direct-K20_total','deployed_B_total'])+' |')
    lines+=['','## 结果范围','',
            '这是同一已选权重、同一 seed=2035 的测试推理对照。改变反向步数不改变候选终点覆盖；'
            '所测终点四项中的 JFDE、minFDE 恒等。时间重复反映硬件运行波动，不是独立训练或独立场景。',
            '其他实验仅列于 EXPERIMENT_PLAN_ZH.md，本轮未启动训练、候选数量改变或额外消融。']
    text=(DOC/'README.md').read_text()
    if '## 精度与时延的实际变化' in text:text=text.split('## 精度与时延的实际变化')[0].rstrip()
    (DOC/'README.md').write_text(text+'\n'+'\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int);p.add_argument('--push',action='store_true')
    args=p.parse_args()
    if args.pid:
        while True:
            try:
                cmd=Path(f'/proc/{args.pid}/cmdline').read_bytes()
                if b'ddim_efficiency.run' not in cmd:break
            except FileNotFoundError:break
            time.sleep(30)
    receipt=DOC/'SCORE_RECEIPT.json'
    if not receipt.exists():
        (RUN/'FINISH_STATUS.json').write_text(json.dumps(dict(status='RUN_INCOMPLETE',
            reason='Worker stopped before global score receipt; inspect run.log; resume the same run.'),indent=2))
        return
    assert json.loads(receipt.read_text())['status']=='COMPLETE'
    explain()
    fig=call([sys.executable,'-m','direct_k20.ddim_efficiency.figures'],check=False)
    qa=dict(render_returncode=fig.returncode,visual_review='pending human/model inspection')
    if fig.returncode==0:
        skill=Path('/home/ee615/.codex/skills/nature-figure/scripts')
        pdf=DOC/'figures/ddim_accuracy_latency.pdf'
        for script,options in [('audit_pdf_text.py',['--json']),
                ('audit_figure_collisions.py',['--json-out',str(DOC/'figures/COLLISIONS.json')])]:
            result=call([sys.executable,str(skill/script),str(pdf),*options],check=False)
            qa[script]=dict(returncode=result.returncode,output=result.stdout)
    (DOC/'FIGURE_QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))
    branch=call(['git','branch','--show-current']).stdout.strip()
    assert branch==BRANCH
    call(['git','add','direct_k20/model.py','direct_k20/ddim_efficiency',
          'docs/research/direct_k20_ddim_efficiency_20261202'])
    changed=call(['git','diff','--cached','--quiet'],check=False)
    if changed.returncode:
        call(['git','commit','-m','Archive frozen six-dataset DDIM step and inference cost study'])
    sha=call(['git','rev-parse','HEAD']).stdout.strip()
    status=dict(status='ARCHIVED',local_sha=sha,remote_sha=None)
    if args.push:
        os.environ['GIT_SSH_COMMAND']='ssh -p 443 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -o BatchMode=yes -o ConnectTimeout=20'
        remote='git@github.com:WuYanXingege/RSJG.git'
        call(['git','push',remote,f'HEAD:refs/heads/{BRANCH}'])
        remote_sha=call(['git','ls-remote',remote,f'refs/heads/{BRANCH}']).stdout.split()[0]
        assert remote_sha==sha
        status.update(status='PUSHED_VERIFIED',remote_sha=remote_sha)
    (RUN/'FINISH_STATUS.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status),flush=True)


if __name__=='__main__':main()
