# -*- coding: utf-8 -*-
"""
generate_mouthpiece_designspace_variants_v2.py

Gera variações STL para uma ou várias boquilhas:
- baffle: raise/lower/rollover/step/parabolic
- câmara: expand/contract/oval/horseshoe/round/square
- throat/venturi: expand/contract/venturi_smooth
- trilhos: rail_rounding/rail_narrow
- abertura: tip_opening_open/tip_opening_close
- facing: facing_longer/facing_shorter/facing_curve_raise/facing_curve_lower

Uso:
    python generate_mouthpiece_designspace_variants_v2.py --input_dir "stls_base" --out_dir "designspace" --percents "3,5,10" --combine_pairs
"""
from __future__ import annotations
import argparse, json, shutil, re
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
import trimesh

from mouthpiece_mesh_facing_tools import (
    configure_facing, export_mesh_closed, repair_mesh_non_voxel,
    elliptical_facing_delta, apply_table_protection, mesh_quality_report
)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(str(s)).stem).strip("_") or "mouthpiece"

def safe_norm(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v if n < eps else v / n

def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    mesh = repair_mesh_non_voxel(mesh)
    if mesh.vertices.shape[0] == 0:
        raise ValueError(f"STL sem vértices válidos: {path}")
    return mesh

def build_basis(axis):
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9: tmp = np.array([0.0, 1.0, 0.0])
    u = safe_norm(np.cross(axis, tmp)); w = safe_norm(np.cross(axis, u))
    return u, w

def estimate_axis(mesh):
    X = mesh.vertices - mesh.vertices.mean(axis=0)
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    axis = safe_norm(vh[0])
    # orientar: ponta tende a menor área
    p = mesh.vertices @ axis; pmin, pmax = p.min(), p.max(); span = max(pmax-pmin, 1e-9)
    def area_at(c):
        pts = mesh.vertices[np.abs(p-c) < span*0.04]
        if len(pts) < 10: return np.inf
        u,w=build_basis(axis); q=np.c_[pts@u, pts@w]
        return (q[:,0].ptp()*q[:,1].ptp()*0.65)
    if area_at(pmax-span*0.04) < area_at(pmin+span*0.04): axis = -axis
    return axis

@dataclass
class Frame:
    axis: np.ndarray; u: np.ndarray; w: np.ndarray; center: np.ndarray
    xnorm: np.ndarray; y: np.ndarray; z: np.ndarray; radial: np.ndarray
    width: float; height: float; span: float

def make_frame(mesh):
    axis = estimate_axis(mesh); u,w = build_basis(axis); pts = mesh.vertices
    proj = pts @ axis; pmin,pmax = proj.min(), proj.max(); span=max(pmax-pmin, 1e-12)
    xnorm = (proj-pmin)/span; center = pts.mean(axis=0)
    y = (pts-center)@u; z=(pts-center)@w
    radial = pts-center; rn=np.linalg.norm(radial, axis=1); out=np.zeros_like(radial); m=rn>1e-12; out[m]=radial[m]/rn[m,None]
    return Frame(axis,u,w,center,xnorm,y,z,out,float(np.percentile(np.abs(y),95))+1e-9,float(np.percentile(np.abs(z),95))+1e-9,span)

def win(x,a,b,s=0.08): return 1/(1+np.exp(-(x-a)/s))*1/(1+np.exp((x-b)/s))
def roof(f, inv=False):
    z = -f.z if inv else f.z
    return np.clip((z/f.height+0.1)/1.1,0,1)
def floor(f, inv=False): return roof(f, not inv)
def side(f): return np.clip(np.abs(f.y)/f.width,0,1)
def center_mask(f): return 1-side(f)
def disp(mesh, d):
    m=mesh.copy(); m.vertices=m.vertices+d; return m

def baffle_raise(m,f,p,inv=False): return disp(m, f.w[None,:]*(p/100*f.height*win(f.xnorm,.04,.36)*roof(f,inv))[:,None])
def baffle_lower(m,f,p,inv=False): return disp(m,-f.w[None,:]*(p/100*f.height*win(f.xnorm,.04,.36)*roof(f,inv))[:,None])
def rollover_baffle(m,f,p,inv=False):
    x=f.xnorm; c=np.exp(-.5*((x-.18)/.11)**2)-.35*np.exp(-.5*((x-.42)/.16)**2)
    return disp(m, f.w[None,:]*(p/100*f.height*c*roof(f,inv))[:,None])
def step_baffle(m,f,p,inv=False): return disp(m, f.w[None,:]*(p/100*f.height*win(f.xnorm,.05,.26,.025)*roof(f,inv))[:,None])
def parabolic_baffle(m,f,p,inv=False):
    x=np.clip((f.xnorm-.04)/.42,0,1); c=4*x*(1-x)*win(f.xnorm,.04,.48)
    return disp(m, f.w[None,:]*(p/100*f.height*c*roof(f,inv))[:,None])
def chamber_expand(m,f,p,inv=False): return disp(m, f.radial*(p/100*min(f.width,f.height)*win(f.xnorm,.30,.82))[:,None])
def chamber_contract(m,f,p,inv=False): return disp(m,-f.radial*(p/100*min(f.width,f.height)*win(f.xnorm,.30,.82))[:,None])
def horseshoe_chamber(m,f,p,inv=False): return disp(m, f.u[None,:]*(p/100*f.width*win(f.xnorm,.32,.80)*side(f)*np.sign(f.y))[:,None])
def oval_chamber(m,f,p,inv=False):
    a=p/100*f.width; w0=win(f.xnorm,.28,.82); return disp(m, f.u[None,:]*(a*w0*side(f)*np.sign(f.y))[:,None]+f.w[None,:]*(.25*a*w0*roof(f,inv))[:,None])
def round_chamber(m,f,p,inv=False):
    a=p/100*min(f.width,f.height)*.6; w0=win(f.xnorm,.32,.82)
    return disp(m, -f.u[None,:]*(.35*a*w0*side(f)*np.sign(f.y))[:,None]+f.w[None,:]*(.45*a*w0*(roof(f,inv)-floor(f,inv)))[:,None])
def square_chamber(m,f,p,inv=False):
    a=p/100*min(f.width,f.height)*.6; w0=win(f.xnorm,.32,.82)
    return disp(m, f.u[None,:]*(.45*a*w0*side(f)*np.sign(f.y))[:,None]-f.w[None,:]*(.25*a*w0*(roof(f,inv)-floor(f,inv)))[:,None])
def throat_expand(m,f,p,inv=False): return disp(m, f.radial*(p/100*min(f.width,f.height)*win(f.xnorm,.68,.94))[:,None])
def throat_contract(m,f,p,inv=False): return disp(m,-f.radial*(p/100*min(f.width,f.height)*win(f.xnorm,.68,.94))[:,None])
def venturi_smooth(m,f,p,inv=False):
    x=f.xnorm; prof=.45*np.exp(-.5*((x-.58)/.10)**2)+.45*np.exp(-.5*((x-.86)/.10)**2)-np.exp(-.5*((x-.72)/.08)**2)
    return disp(m, f.radial*(p/100*min(f.width,f.height)*prof)[:,None])
def rail_rounding(m,f,p,inv=False): return disp(m, f.u[None,:]*(p/100*f.width*.45*win(f.xnorm,.02,.48)*side(f)**2*np.sign(f.y))[:,None])
def rail_narrow(m,f,p,inv=False): return disp(m,-f.u[None,:]*(p/100*f.width*.35*win(f.xnorm,.02,.52)*side(f)**2*np.sign(f.y))[:,None])
def tip_opening_open(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="tip_open", invert_roof=inv))

def tip_opening_close(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="tip_close", invert_roof=inv))

def facing_longer(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="longer", invert_roof=inv))

def facing_shorter(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="shorter", invert_roof=inv))

def facing_curve_raise(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="raise", invert_roof=inv))

def facing_curve_lower(m,f,p,inv=False):
    return disp(m, elliptical_facing_delta(f, p, mode="lower", invert_roof=inv))

def longitudinal_microgrooves(m,f,p,inv=False):
    a=p/100*min(f.width,f.height)*.15; g=np.sin(8*np.pi*(f.y/f.width)); return disp(m, f.radial*(a*win(f.xnorm,.28,.86)*roof(f,inv)*g)[:,None])

OPERATIONS: Dict[str, Callable] = {k:v for k,v in globals().items() if k in [
'baffle_raise','baffle_lower','rollover_baffle','step_baffle','parabolic_baffle','chamber_expand','chamber_contract','horseshoe_chamber','oval_chamber','round_chamber','square_chamber','throat_expand','throat_contract','venturi_smooth','rail_rounding','rail_narrow','tip_opening_open','tip_opening_close','facing_longer','facing_shorter','facing_curve_raise','facing_curve_lower','longitudinal_microgrooves']}
GROUP={k:('baffle' if 'baffle' in k else 'chamber_type' if k in ['horseshoe_chamber','oval_chamber','round_chamber','square_chamber'] else 'chamber' if 'chamber' in k else 'opening' if 'tip_opening' in k else 'facing' if 'facing' in k else 'throat' if 'throat' in k or 'venturi' in k else 'rails' if 'rail' in k else 'surface') for k in OPERATIONS}

def note(op): return {'baffle_raise':'baffle mais alto/brilhante','baffle_lower':'baffle mais baixo/escuro','rollover_baffle':'rollover progressivo','step_baffle':'step baffle agressivo','parabolic_baffle':'baffle parabólico BLC','chamber_expand':'câmara maior','chamber_contract':'câmara menor','horseshoe_chamber':'câmara horseshoe','oval_chamber':'câmara oval','round_chamber':'câmara arredondada','square_chamber':'câmara mais quadrada','throat_expand':'garganta maior','throat_contract':'garganta menor','venturi_smooth':'venturi suave','rail_rounding':'trilhos arredondados','rail_narrow':'trilhos/canal estreitos','tip_opening_open':'abertura maior','tip_opening_close':'abertura menor','facing_longer':'facing longo','facing_shorter':'facing curto','facing_curve_raise':'curva de face elevada','facing_curve_lower':'curva de face abaixada','longitudinal_microgrooves':'micro-ranhuras longitudinais'}.get(op,'')

def export_mesh(mesh, path):
    # Exporta sempre com reparo não-voxel e relatório de qualidade ao lado do STL.
    return export_mesh_closed(mesh, path)

def parse_list(s): return [x.strip() for x in s.split(',') if x.strip()]
def percents(args):
    vals=[]
    if args.percents: vals += [float(x) for x in parse_list(args.percents)]
    if args.percent is not None: vals.append(float(args.percent))
    if not vals: vals=[5.0,10.0]
    vals=sorted(set(vals))
    bad=[v for v in vals if v<1 or v>50]
    if bad: raise ValueError(f'Percentuais fora de 1-50: {bad}')
    return vals

def inputs(args):
    ps=[]
    if args.input: ps.append(Path(args.input))
    if args.input_dir: ps += sorted(Path(args.input_dir).glob('*.stl'))
    ps=[p for p in ps if p.exists()]
    if not ps: raise FileNotFoundError('Use --input ou --input_dir com STL válidos')
    return ps

def ops(args):
    if args.operations.lower()=='all': return list(OPERATIONS)
    o=parse_list(args.operations); bad=[x for x in o if x not in OPERATIONS]
    if bad: raise ValueError(f'Operações inválidas: {bad}. Válidas: {list(OPERATIONS)}')
    return o

def apply_seq(base, operations, pct_values, inv):
    m = base.copy()
    for op, p in zip(operations, pct_values):
        fr = make_frame(m)
        changed = OPERATIONS[op](m, fr, p, inv)
        # Mantém a mesa reta após a distância de facing.
        m = apply_table_protection(m, changed, fr, invert_roof=inv)
    return m

def generate_one(stl, root, args, pct_values, operation_list):
    mid=slug(stl.name); out=root/mid; orig=out/'original'; var=out/'variants'; orig.mkdir(parents=True,exist_ok=True); var.mkdir(exist_ok=True)
    shutil.copy2(stl, orig/stl.name); base=load_mesh(str(stl)); rows=[]; idx=0
    def add_row(path, op1,p1,op2='',p2='',ctype='single'):
        nonlocal idx; idx+=1
        rows.append({'variant_id':idx,'source_stl':str(stl),'source_name':stl.name,'mouthpiece_id':mid,'variant_stl':str(path),'operation_1':op1,'operation_group_1':GROUP.get(op1,''),'percent_1':p1,'operation_2':op2,'operation_group_2':GROUP.get(op2,''),'percent_2':p2,'combination_type':ctype,'notes':note(op1)+((' + '+note(op2)) if op2 else '')})
    for op in operation_list:
        for p in pct_values:
            if args.max_variants_per_stl and idx>=args.max_variants_per_stl: break
            name=f'{mid}__{op}__{p:.1f}pct.stl'.replace('.','p')
            if not name.endswith('.stl'): name += '.stl'
            path=var/name; export_mesh(apply_seq(base,[op],[p],args.invert_roof), path); add_row(path,op,p)
        if args.max_variants_per_stl and idx>=args.max_variants_per_stl: break
    if args.combine_pairs and (not args.max_variants_per_stl or idx<args.max_variants_per_stl):
        for a,b in combinations(operation_list,2):
            for p in pct_values:
                if args.max_variants_per_stl and idx>=args.max_variants_per_stl: break
                name=f'{mid}__{a}+{b}__{p:.1f}pct.stl'.replace('.','p')
                if not name.endswith('.stl'): name+='.stl'
                path=var/name; export_mesh(apply_seq(base,[a,b],[p,p],args.invert_roof), path); add_row(path,a,p,b,p,'pair')
            if args.max_variants_per_stl and idx>=args.max_variants_per_stl: break
    df=pd.DataFrame(rows); df.to_csv(out/'manifest_variants.csv', index=False, encoding='utf-8-sig')
    (out/'manifest_variants.json').write_text(json.dumps({'input':str(stl),'mouthpiece_id':mid,'n_variants':len(df),'percents':pct_values,'operations':operation_list,'combine_pairs':args.combine_pairs,'variants':rows}, indent=2, ensure_ascii=False), encoding='utf-8')
    return df

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input'); ap.add_argument('--input_dir'); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--percent', type=float); ap.add_argument('--percents')
    ap.add_argument('--operations', default='all'); ap.add_argument('--combine_pairs', action='store_true')
    ap.add_argument('--max_variants_per_stl', type=int, default=0); ap.add_argument('--invert_roof', action='store_true')
    ap.add_argument('--facing_length', type=float, default=25.0, help='Distância da ponta ao ponto de inflexão/facing break em mm.')
    ap.add_argument('--base_tip_opening', type=float, default=1.10, help='Abertura base na ponta em mm usada na curva elíptica.')
    ap.add_argument('--no_table_protection', action='store_true', help='Desativa proteção da mesa reta após o facing break.')
    ap.add_argument('--no_repair_on_export', action='store_true', help='Exporta sem reparo não-voxel.')
    ap.add_argument('--no_meshfix', action='store_true', help='Não tenta PyMeshFix no reparo não-voxel.')
    ap.add_argument('--no_repair_reports', action='store_true', help='Não grava *.mesh_quality.json.')
    args=ap.parse_args(); root=Path(args.out_dir); root.mkdir(parents=True,exist_ok=True)
    configure_facing(
        facing_length_mm=args.facing_length,
        tip_opening_mm=args.base_tip_opening,
        protect_table=not args.no_table_protection,
        repair_on_export=not args.no_repair_on_export,
        use_meshfix=not args.no_meshfix,
        write_reports=not args.no_repair_reports,
    )
    all_rows=[]; pct_values=percents(args); op_list=ops(args)
    for stl in inputs(args):
        print('[GERANDO]', stl); all_rows.append(generate_one(stl,root,args,pct_values,op_list))
    master=pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame(); master.to_csv(root/'master_manifest_variants.csv', index=False, encoding='utf-8-sig')
    print('\n===== DESIGN SPACE GERADO ====='); print('STLs base:', len(all_rows)); print('Variações:', len(master)); print('Manifest:', root/'master_manifest_variants.csv')
if __name__=='__main__': main()
