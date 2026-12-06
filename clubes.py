"""
LIGAS DE CLUBES — mismo modelo estadístico del proyecto (Elo + ataque/defensa + casa por equipo, Dixon-Coles)
aplicado a 10 ligas, con BACKTEST walk-forward semana a semana y comparación honesta contra las cuotas de cierre.

Datos: football-data.co.uk (resultados + cuotas promedio de cierre).  Se descargan en datos_externos/clubes/.
  Ligas grandes (temporadas 24/25, 25/26, 26/27): E0 Inglaterra, SP1 España, I1 Italia, D1 Alemania, F1 Francia,
  T1 Turquía, G1 Grecia; segundas divisiones E1, I2, D2, SP2, F2.   Ligas "nuevas" (archivo único): NOR Noruega, DNK Dinamarca, AUT Austria.

Protocolo (sin mirar el futuro):
  - cada semana se reentrena con TODO lo jugado antes y se pronostica esa semana;
  - hiperparámetros y peso de la mezcla con la casa se eligen SOLO con la temporada de selección (25/26 o 2025);
  - se reporta la temporada en curso (26/27 o 2026) como prueba final.

Uso:
  python clubes.py --backtest                       # corre todo y escribe RESULTADOS_CLUBES.md
  python clubes.py --partidos "Juventus-Udinese" "Tromso-Start"   [--cuotas 1.43,3.9,8.2,2.48,1.44 ...]
"""
import argparse
import csv
import difflib
import json
import os
import subprocess
import sys
from datetime import date, datetime
from multiprocessing import Pool

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(AQUI, 'datos_externos', 'clubes')
BASE = 'https://football-data.co.uk'
GRANDES = {'E0': 'Inglaterra', 'SP1': 'España', 'I1': 'Italia', 'D1': 'Alemania', 'F1': 'Francia',
           'T1': 'Turquía', 'G1': 'Grecia',
           'E1': 'Inglaterra 2ª', 'I2': 'Italia 2ª', 'D2': 'Alemania 2ª', 'SP2': 'España 2ª', 'F2': 'Francia 2ª'}
NUEVAS = {'NOR': 'Noruega', 'DNK': 'Dinamarca', 'AUT': 'Austria'}
TEMP_GRANDES = ['2425', '2526', '2627']
SELECCION = {'grandes': '2526', 'NOR': '2025', 'DNK': '2025/2026', 'AUT': '2025/2026'}
PRUEBA = {'grandes': '2627', 'NOR': '2026', 'DNK': '2026/2027', 'AUT': '2026/2027'}
ORIGEN = date(2023, 7, 1)
REJILLA = [dict(xi=x, ridge=r, ridge_h=30.0) for x in (0.005, 0.02) for r in (4.0, 12.0)]
ALPHAS = (0.5, 0.75, 1.0)
PESOS_CASA = np.round(np.arange(0, 1.01, 0.1), 2)
SALIDA = os.path.join(AQUI, 'resultados_clubes.json')


# ------------------------------------------------------------------ datos
def descargar(forzar=False):
    os.makedirs(DIR, exist_ok=True)
    urls = [(f'{l}_{s}.csv', f'{BASE}/mmz4281/{s}/{l}.csv') for l in GRANDES for s in TEMP_GRANDES]
    urls += [(f'{l}.csv', f'{BASE}/new/{l}.csv') for l in NUEVAS]
    for nombre, url in urls:
        ruta = os.path.join(DIR, nombre)
        actual = TEMP_GRANDES[-1] in nombre or nombre[:-4] in NUEVAS
        if forzar and actual or not os.path.exists(ruta):
            subprocess.run(['curl', '-sfL', '-o', ruta, url], check=True)


def _f(r, *claves):
    for k in claves:
        v = r.get(k, '')
        try:
            if v not in ('', None):
                return float(v)
        except ValueError:
            pass
    return None


def _fecha(s):
    for fmt in ('%d/%m/%Y', '%d/%m/%y'):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def cargar(liga):
    """Lista de dicts ordenada por fecha: fecha, temp, local, visita, gh, ga, c1x2 (cierre) y cou (más/menos 2.5)."""
    filas = []
    if liga in GRANDES:
        fuentes = [(os.path.join(DIR, f'{liga}_{s}.csv'), s) for s in TEMP_GRANDES]
    else:
        fuentes = [(os.path.join(DIR, f'{liga}.csv'), None)]
    for ruta, temp in fuentes:
        if not os.path.exists(ruta):
            continue
        for r in csv.DictReader(open(ruta, encoding='utf-8-sig', errors='replace')):
            r = {k.strip() if k else k: v for k, v in r.items()}
            f = _fecha(r.get('Date', ''))
            local, visita = r.get('HomeTeam') or r.get('Home'), r.get('AwayTeam') or r.get('Away')
            gh, ga = _f(r, 'FTHG', 'HG'), _f(r, 'FTAG', 'AG')
            if f is None or not local or gh is None or ga is None or f < ORIGEN:
                continue
            c = [_f(r, f'AvgC{x}', f'PSC{x}', f'Avg{x}', f'B365C{x}', f'B365{x}') for x in 'HDA']
            ou = [_f(r, f'AvgC{x}2.5', f'Avg{x}2.5', f'B365C{x}2.5') for x in '><']
            filas.append(dict(fecha=f, temp=temp or r['Season'], local=local.strip(), visita=visita.strip(),
                              gh=int(gh), ga=int(ga), c1x2=c if None not in c else None,
                              cou=ou if None not in ou else None))
    filas.sort(key=lambda x: x['fecha'])
    return filas


def semana(f):
    return (f - ORIGEN).days // 7


# ------------------------------------------------------------------ modelo
def _liga_obj(filas):
    from nucleo import Liga, Partido
    equipos = sorted({x['local'] for x in filas} | {x['visita'] for x in filas})
    ix = {e: i for i, e in enumerate(equipos)}
    ps = [Partido(semana(x['fecha']), ix[x['local']], ix[x['visita']], x['gh'], x['ga'], 1, x['temp']) for x in filas]
    return Liga('clubes', equipos, ps, np.full(len(equipos), 1500.0), 20.0, 60.0), ix, ps


def _trabajo(args):
    """Walk-forward de una liga con una combinación de hiperparámetros: devuelve {alpha: [matrices por partido]}."""
    import torch
    torch.set_num_threads(1)
    import modelo_mejorado as mm
    liga_id, hp, temps = args
    filas = cargar(liga_id)
    L, ix, ps = _liga_obj(filas)
    objetivo = [k for k, x in enumerate(filas) if x['temp'] in temps]
    out = {a: {} for a in ALPHAS}
    for w in sorted({ps[k].t for k in objetivo}):
        train = [p for p in ps if p.t < w]
        test_k = [k for k in objetivo if ps[k].t == w]
        comp = mm.Componentes(L, train, w, hp['xi'], hp['ridge'], hp['ridge_h'])
        for a in ALPHAS:
            for k, M in zip(test_k, comp.matrices([ps[k] for k in test_k], a)):
                out[a][k] = M
    return liga_id, json.dumps(hp), out


# ------------------------------------------------------------------ métricas
def sin_margen(c):
    p = 1 / np.asarray(c, float)
    return p / p.sum()


def p1x2(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


def p_mas25(M):
    i, j = np.indices(M.shape)
    return M[i + j > 2.5].sum()


def mezcla(pm, pc, w):
    q = pm ** (1 - w) * pc ** w
    return q / q.sum()


def ll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def rps(P, y):
    Y = np.eye(3)[y]
    return float(((np.cumsum(P, 1)[:, :2] - np.cumsum(Y, 1)[:, :2]) ** 2).sum(1).mean() / 2)


def evaluar(filas, mats, ks, w_casa=0.0):
    ks = [k for k in ks if filas[k]['c1x2']]
    y = np.array([0 if filas[k]['gh'] > filas[k]['ga'] else 1 if filas[k]['gh'] == filas[k]['ga'] else 2 for k in ks])
    Pm = np.array([p1x2(mats[k]) for k in ks])
    Pc = np.array([sin_margen(filas[k]['c1x2']) for k in ks])
    Pf = np.array([mezcla(a, b, w_casa) for a, b in zip(Pm, Pc)])
    top3 = np.mean([(filas[k]['gh'], filas[k]['ga']) in
                    [tuple(np.unravel_index(o, mats[k].shape)) for o in np.argsort(mats[k], axis=None)[::-1][:3]]
                    for k in ks])
    ko = [k for k in ks if filas[k]['cou']]
    yo = np.array([filas[k]['gh'] + filas[k]['ga'] > 2.5 for k in ko])
    pom = np.array([p_mas25(mats[k]) for k in ko])
    poc = np.array([sin_margen(filas[k]['cou'])[0] for k in ko])
    llo = lambda p: float(-np.mean(np.where(yo, np.log(p), np.log(1 - p)))) if len(ko) else None
    return dict(n=len(ks), ll_modelo=ll(Pm, y), ll_casa=ll(Pc, y), ll_mezcla=ll(Pf, y),
                rps_modelo=rps(Pm, y), rps_casa=rps(Pc, y), rps_mezcla=rps(Pf, y),
                acc_modelo=float((Pm.argmax(1) == y).mean()), acc_casa=float((Pc.argmax(1) == y).mean()),
                acc_mezcla=float((Pf.argmax(1) == y).mean()), top3_marcador=float(top3),
                n_ou=len(ko), ll_ou_modelo=llo(pom), ll_ou_casa=llo(poc),
                acc_ou_modelo=float(((pom > .5) == yo).mean()) if len(ko) else None,
                acc_ou_casa=float(((poc > .5) == yo).mean()) if len(ko) else None)


def apuestas_valor(filas, mats, ks, w_casa, umbral):
    """Apuesta 1 unidad al resultado 1X2 cuyo valor esperado (prob. fusionada x cuota de cierre) supera 1+umbral."""
    gan, n = 0.0, 0
    for k in ks:
        f = filas[k]
        if not f['c1x2']:
            continue
        p = mezcla(p1x2(mats[k]), sin_margen(f['c1x2']), w_casa)
        ve = p * np.array(f['c1x2']) - 1
        r = int(ve.argmax())
        if ve[r] > umbral:
            n += 1
            y = 0 if f['gh'] > f['ga'] else 1 if f['gh'] == f['ga'] else 2
            gan += (f['c1x2'][r] - 1) if r == y else -1
    return n, (gan / n if n else 0.0)


def temps_de(liga, cual):
    d = SELECCION if cual == 'sel' else PRUEBA
    return [d['grandes'] if liga in GRANDES else d[liga]]


def backtest(procesos=4):
    descargar()
    ligas = list(GRANDES) + list(NUEVAS)
    tareas = [(l, hp, temps_de(l, 'sel') + temps_de(l, 'prueba')) for l in ligas for hp in REJILLA]
    res = {}
    with Pool(procesos) as pool:
        for liga_id, hp, out in pool.imap_unordered(_trabajo, tareas):
            res.setdefault(liga_id, {})[hp] = out
            print('listo', liga_id, hp, flush=True)
    import pickle
    pickle.dump(res, open(os.path.join(DIR, 'walkforward.pkl'), 'wb'))
    informe = {}
    for l in ligas:
        filas = cargar(l)
        ks_sel = [k for k, x in enumerate(filas) if x['temp'] in temps_de(l, 'sel')]
        ks_pru = [k for k, x in enumerate(filas) if x['temp'] in temps_de(l, 'prueba')]
        # 1) hiperparámetros del modelo: mejor log-loss 1X2 en la temporada de selección
        cand = [(evaluar(filas, d[a], ks_sel)['ll_modelo'], hp, a) for hp, d in res[l].items() for a in ALPHAS]
        _, hp, a = min(cand, key=lambda z: z[0])
        mats = res[l][hp][a]
        # 2) peso de la casa en la mezcla, también con la temporada de selección
        w = min(PESOS_CASA, key=lambda w: evaluar(filas, mats, ks_sel, w)['ll_mezcla'])
        # 3) umbral de valor, también con la temporada de selección
        um = max((0.02, 0.05, 0.10, 0.15), key=lambda u: (lambda n, roi: roi if n >= 30 else -9)(*apuestas_valor(filas, mats, ks_sel, w, u)))
        informe[l] = dict(nombre={**GRANDES, **NUEVAS}[l], hp=json.loads(hp), alpha=a, peso_casa=float(w), umbral=um,
                          seleccion=evaluar(filas, mats, ks_sel, w), prueba=evaluar(filas, mats, ks_pru, w),
                          valor_sel=apuestas_valor(filas, mats, ks_sel, w, um),
                          valor_prueba=apuestas_valor(filas, mats, ks_pru, w, um))
    json.dump(informe, open(SALIDA, 'w'), indent=1, ensure_ascii=False)
    escribir_md(informe)
    return informe


def escribir_md(inf):
    L = ['# Backtest ligas de clubes (walk-forward semanal)', '',
         'Modelo estadístico del proyecto reentrenado cada semana con lo jugado antes. Hiperparámetros, peso de la casa',
         'y umbral de valor elegidos SOLO con la temporada anterior; la tabla muestra la temporada en curso (prueba).',
         'Log-loss: menor es mejor. "Casa" = cuotas promedio de cierre sin margen.', '',
         '| Liga | n | Acierto 1X2 modelo / casa / mezcla | Log-loss modelo / casa / mezcla | Peso casa | O/U 2.5 acierto modelo / casa | Top-3 marcador | Apuestas valor (n, ROI) |',
         '|---|---|---|---|---|---|---|---|']
    for l, d in inf.items():
        p = d['prueba']
        ou = f"{p['acc_ou_modelo']:.0%} / {p['acc_ou_casa']:.0%}" if p['acc_ou_modelo'] is not None else '—'
        n, roi = d['valor_prueba']
        L.append(f"| {d['nombre']} | {p['n']} | {p['acc_modelo']:.0%} / {p['acc_casa']:.0%} / {p['acc_mezcla']:.0%} | "
                 f"{p['ll_modelo']:.3f} / {p['ll_casa']:.3f} / {p['ll_mezcla']:.3f} | {d['peso_casa']:.1f} | {ou} | "
                 f"{p['top3_marcador']:.0%} | {n}, {roi:+.1%} |")
    open(os.path.join(AQUI, 'RESULTADOS_CLUBES.md'), 'w').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------ pronóstico
def buscar_equipo(nombre, ligas=None):
    import unicodedata
    norm = lambda s: unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower().replace('ø', 'o')
    mejor = (0, None, None)
    for l in (ligas or list(GRANDES) + list(NUEVAS)):
        equipos = {x['local'] for x in cargar(l)[-400:]}
        for e in equipos:
            r = difflib.SequenceMatcher(None, norm(nombre), norm(e)).ratio()
            if norm(nombre) in norm(e) or norm(e) in norm(nombre):
                r = max(r, 0.9)
            if r > mejor[0]:
                mejor = (r, l, e)
    return mejor


def pronosticar(local, visita, cuotas=None):
    import torch
    torch.set_num_threads(1)
    import modelo_mejorado as mm
    r1, l1, e1 = buscar_equipo(local)
    r2, l2, e2 = buscar_equipo(visita, [l1])
    if min(r1, r2) < 0.8:
        raise ValueError(f'No reconozco con seguridad {local!r}/{visita!r} (mejor: {e1}/{e2} en {l1}); escribe el nombre como en la liga')
    filas = cargar(l1)
    L, ix, ps = _liga_obj(filas)
    inf = json.load(open(SALIDA)) if os.path.exists(SALIDA) else {}
    d = inf.get(l1, dict(hp=dict(xi=0.005, ridge=4.0, ridge_h=30.0), alpha=0.75, peso_casa=0.6))
    from nucleo import Partido
    w = semana(date.today())
    comp = mm.Componentes(L, ps, w, **d['hp'])
    M = comp.matrices([Partido(w, ix[e1], ix[e2], 0, 0, 1, 'x')], d['alpha'])[0]
    Mf = M
    if cuotas:
        from pronosticar_selecciones import fundir_con_cuotas
        c = list(cuotas) + [None] * (5 - len(cuotas))
        if c[3]:
            Mf = fundir_con_cuotas(M, c[0], c[1], c[2], c[3], c[4], peso=d['peso_casa'])
        else:
            from scipy.optimize import least_squares
            i, j = np.indices(M.shape)
            obj = mezcla(p1x2(M), sin_margen(c[:3]), d['peso_casa'])
            incl = lambda p: (lambda W: W / W.sum())(M * np.exp(p[0] * i + p[1] * j))
            Mf = incl(least_squares(lambda p: [p1x2(incl(p))[0] - obj[0], p1x2(incl(p))[2] - obj[2]], [0, 0]).x)
    ult = [x for x in filas if e1 in (x['local'], x['visita'])][-5:]
    forma = ' '.join(('G' if (x['gh'] > x['ga']) == (x['local'] == e1) and x['gh'] != x['ga'] else 'E' if x['gh'] == x['ga'] else 'P') for x in ult)
    ult2 = [x for x in filas if e2 in (x['local'], x['visita'])][-5:]
    forma2 = ' '.join(('G' if (x['gh'] > x['ga']) == (x['local'] == e2) and x['gh'] != x['ga'] else 'E' if x['gh'] == x['ga'] else 'P') for x in ult2)
    return dict(liga=l1, local=e1, visita=e2, confianza_nombres=(round(r1, 2), round(r2, 2)), M_modelo=M, M=Mf,
                forma_local=forma, forma_visita=forma2)


def resumen(r):
    M = r['M']
    i, j = np.indices(M.shape)
    p = p1x2(M)
    top = [tuple(np.unravel_index(o, M.shape)) for o in np.argsort(M, axis=None)[::-1][:3]]
    lineas = {f'+{x}': M[i + j > x].sum() for x in (0.5, 1.5, 2.5)}
    lineas.update({f'-{x}': M[i + j < x].sum() for x in (2.5, 3.5, 4.5)})
    btts = M[(i > 0) & (j > 0)].sum()
    dc = {'1X': p[0] + p[1], 'X2': p[1] + p[2], '12': p[0] + p[2]}
    pm = p1x2(r['M_modelo'])
    return (f"{r['local']}–{r['visita']} [{r['liga']}] forma {r['forma_local']} | {r['forma_visita']}\n"
            f"  modelo solo 1X2 {pm[0]:.0%}/{pm[1]:.0%}/{pm[2]:.0%} -> fusión {p[0]:.0%}/{p[1]:.0%}/{p[2]:.0%}  "
            + ' '.join(f'{k} {v:.0%}' for k, v in dc.items()) + ' | '
            + ' '.join(f'{k} {v:.0%}' for k, v in lineas.items()) + f' | BTTS {btts:.0%} | '
            + ', '.join(f'{a}-{b}' for a, b in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backtest', action='store_true')
    ap.add_argument('--actualizar', action='store_true', help='vuelve a descargar la temporada en curso')
    ap.add_argument('--partidos', nargs='*', default=[])
    ap.add_argument('--cuotas', nargs='*', default=[], help='por partido: c1,cx,c2[,c_mas2.5,c_menos2.5] o "-"')
    a = ap.parse_args()
    descargar(forzar=a.actualizar)
    if a.backtest:
        backtest()
        print(open(os.path.join(AQUI, 'RESULTADOS_CLUBES.md')).read())
    for n, par in enumerate(a.partidos):
        loc, vis = par.split('-', 1)
        c = a.cuotas[n] if n < len(a.cuotas) and a.cuotas[n] != '-' else None
        r = pronosticar(loc.strip(), vis.strip(), [float(x) for x in c.split(',')] if c else None)
        print(resumen(r))


if __name__ == '__main__':
    sys.exit(main())
