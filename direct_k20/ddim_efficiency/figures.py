"""Render only completed real results; synchronize vector exports and PPTX."""
import csv
import json
import os
from pathlib import Path
import sys
import zipfile
from xml.etree import ElementTree as ET

os.environ.setdefault('MPLCONFIGDIR','/tmp/rsjg-ddim-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/research/direct_k20_ddim_efficiency_20261202'
OUT=DOC/'figures'
SKILL=Path('/home/ee615/.codex/skills/nature-figure/scripts')
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment


def rows(name):
    with (DOC/name).open() as f:return list(csv.DictReader(f))


def powerpoint(stem):
    # Embed current SVG plus a 600-dpi raster fallback, without rasterizing the PDF.
    template=ROOT.parent/'PAPER/figures/figure2_scene_queries.pptx'
    P='http://schemas.openxmlformats.org/presentationml/2006/main'
    A='http://schemas.openxmlformats.org/drawingml/2006/main'
    R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    PK='http://schemas.openxmlformats.org/package/2006/relationships'
    T='http://schemas.openxmlformats.org/package/2006/content-types'
    cx,cy=6583680,2331720
    picture=f'''<p:pic xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}">
      <p:nvPicPr><p:cNvPr id="1001" name="DDIM accuracy and latency vector figure"/>
      <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="rIdDdimPng"><a:extLst>
      <a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">
      <asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main"
      r:embed="rIdDdimSvg"/></a:ext></a:extLst></a:blip>
      <a:stretch><a:fillRect/></a:stretch></p:blipFill>
      <p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
      <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'''
    with zipfile.ZipFile(template) as zi,zipfile.ZipFile(stem.with_suffix('.pptx'),'w',zipfile.ZIP_DEFLATED) as zo:
        for item in zi.infolist():
            data=zi.read(item.filename)
            if item.filename=='ppt/presentation.xml':
                rt=ET.fromstring(data);s=rt.find('{'+P+'}sldSz')
                s.set('cx',str(cx));s.set('cy',str(cy));data=ET.tostring(rt,encoding='utf-8',xml_declaration=True)
            elif item.filename=='ppt/slides/slide1.xml':
                rt=ET.fromstring(data);tree=rt.find('.//{'+P+'}spTree')
                for child in list(tree):
                    if child.tag not in {'{'+P+'}nvGrpSpPr','{'+P+'}grpSpPr'}:tree.remove(child)
                tree.append(ET.fromstring(picture));data=ET.tostring(rt,encoding='utf-8',xml_declaration=True)
            elif item.filename=='ppt/slides/_rels/slide1.xml.rels':
                rt=ET.fromstring(data)
                for rid,target in [('rIdDdimPng','../media/ddim_accuracy_latency.png'),
                                   ('rIdDdimSvg','../media/ddim_accuracy_latency.svg')]:
                    ET.SubElement(rt,'{'+PK+'}Relationship',Id=rid,Type=R+'/image',Target=target)
                data=ET.tostring(rt,encoding='utf-8',xml_declaration=True)
            elif item.filename=='[Content_Types].xml':
                rt=ET.fromstring(data)
                if not any(a.get('Extension')=='svg' for a in rt):
                    ET.SubElement(rt,'{'+T+'}Default',Extension='svg',ContentType='image/svg+xml')
                data=ET.tostring(rt,encoding='utf-8',xml_declaration=True)
            zo.writestr(item,data)
        zo.writestr('ppt/media/ddim_accuracy_latency.svg',stem.with_suffix('.svg').read_bytes())
        zo.writestr('ppt/media/ddim_accuracy_latency.png',stem.with_suffix('.png').read_bytes())


def main():
    receipt=json.loads((DOC/'SCORE_RECEIPT.json').read_text())
    assert receipt['status']=='COMPLETE'
    OUT.mkdir(exist_ok=True)
    for font in (ROOT.parent/'RSJG_EBJD_assets/visualization_fonts/times_new_roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    contract=dict(question='How do reverse steps affect path accuracy and inference cost with endpoints fixed?',
        archetype='quantitative grid',backend='python',size_inches=[7.2,2.55],
        panels=['ETH/UCY equal-fold path errors relative to 20 steps',
                'SDD path errors relative to 20 steps','Synchronized resident inference latency'],
        endpoints='All windows verified; JFDE/minFDE constant, not assigned a correlation coefficient',
        uncertainty='One fixed inference seed for accuracy; repeated-window timing summarized descriptively',
        typography='Times New Roman; editable text, glyph floor 5pt',
        formats=['PDF','SVG','PNG600dpi','PPTX with vector artwork and raster fallback'])
    (OUT/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2))
    plt.rcParams.update({'font.family':'Times New Roman','font.size':7.5,'axes.titlesize':8.5,
        'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':.65,'legend.frameon':False})
    data=rows('SUMMARY.csv');timing=rows('LATENCY_SUMMARY.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.55))
    fig.subplots_adjust(left=.075,right=.985,bottom=.22,top=.78,wspace=.50)
    x=np.array([5,10,20,40])
    source=[]
    for ax,fold,title in zip(axes[:2],('ETHUCY_equal_fold','sdd'),('ETH/UCY','SDD')):
        rs={int(r['steps']):r for r in data if r['fold']==fold and r['group']=='all'}
        for metric,color,marker in [('JADE','#325B83','o'),('minADE','#BD8045','s')]:
            y=np.array([100*(float(rs[s][metric])/float(rs[20][metric])-1) for s in x])
            ax.plot(x,y,color=color,marker=marker,markersize=3.4,lw=1.3,label=metric)
            source.extend(dict(panel=title,series=metric,steps=int(s),value=float(v)) for s,v in zip(x,y))
        ax.axhline(0,color='.7',lw=.6,linestyle=':')
        ax.set_title(title,pad=9);ax.set_ylabel('Error change from 20 steps (%)')
        ax.legend(loc='best',fontsize=7)
    for fold,label,color,marker in [('ETHUCY','ETH/UCY','#325B83','o'),('sdd','SDD','#BD8045','s')]:
        y=[]
        for step in x:
            rs=[r for r in timing if r['model']=='Direct-K20' and int(r['steps'])==step
                and r['group']=='sample_all' and ((fold=='sdd' and r['fold']=='sdd') or
                                                (fold=='ETHUCY' and r['fold']!='sdd'))]
            assert len(rs)==(1 if fold=='sdd' else 5)
            y.append(float(np.mean([float(r['mean_ms']) for r in rs])))
        axes[2].plot(x,y,color=color,marker=marker,markersize=3.4,lw=1.3,label=label)
        source.extend(dict(panel='Latency',series=label,steps=int(s),value=float(v)) for s,v in zip(x,y))
    axes[2].set_title('Inference cost',pad=9);axes[2].set_ylabel('Latency per window (ms)')
    axes[2].legend(loc='upper left',fontsize=7)
    for i,ax in enumerate(axes):
        ax.set_xticks(x);ax.set_xlabel('DDIM steps');ax.set_xlim(2,43)
        ax.text(-.27,1.17,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=9)
        ax.tick_params(length=2.5,width=.65)
    fig.canvas.draw();stem=OUT/'ddim_accuracy_latency'
    require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',
        overlay_svg=str(stem)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=600)
    plt.close(fig)
    with (OUT/'SOURCE_DATA.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(source[0]));w.writeheader();w.writerows(source)
    powerpoint(stem)


if __name__=='__main__':main()
