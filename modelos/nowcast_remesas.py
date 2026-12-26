"""Nowcast de las remesas de Nicaragua (ejercicio académico, no es dato oficial).

1. STL robusto sobre logaritmos, lo que equivale a estacionalidad multiplicativa.
2. El crecimiento interanual de la tendencia de Nicaragua se explica con el de las tendencias de
   Honduras, Guatemala y El Salvador. La brecha del último mes observado se desvanece a razón RHO.
3. Regresión del logaritmo de las remesas sobre tendencia, factor estacional propio y factor
   irregular común de los tres vecinos. Se evalúa con los valores proyectados.
4. Prueba en tiempo casi real: en cada mes de origen se repite todo con 20 meses sin dato de Nicaragua.
5. Cuantiles condicionales (5, 25, 50, 75, 95) iguales al pronóstico más los cuantiles conformal de
   sus errores. Equivale a una regresión cuantílica con pendiente uno sobre el pronóstico. Con pendiente
   libre el cuantil 95 es inestable, porque solo hay un episodio como el de 2022 y 2023.
6. Densidad t sesgada de Azzalini y Capitanio ajustada a los cuantiles, como en Adrian, Boyarchenko
   y Giannone (2019), truncada en cero porque se impone que la variación interanual no sea negativa.

Uso: python3 modelos/nowcast_remesas.py   (requiere numpy, pandas, scipy y statsmodels)
"""
import json, pathlib, warnings
import numpy as np, pandas as pd
from scipy import stats, optimize
from statsmodels.tsa.seasonal import STL
warnings.filterwarnings('ignore')

RAIZ = pathlib.Path(__file__).resolve().parents[1]
V, H, RHO, TAUS = ['HND', 'GTM', 'SLV'], 20, 0.9, [.05, .25, .5, .75, .95]
raw = json.loads((RAIZ / 'datos/remesas.json').read_text())
df = pd.DataFrame({c: pd.Series(v) for c, v in raw.items()})
df.index = pd.PeriodIndex(df.index, freq='M'); df = df.sort_index(); L = np.log(df)
ULT = L.NIC.last_valid_index()
assert L.index[-1] >= ULT + H - 1

def stl(x):
    r = STL(x.dropna().to_timestamp(), period=12, seasonal=13, robust=True).fit()
    return [pd.Series(np.asarray(z), index=x.dropna().index) for z in (r.trend, r.seasonal, r.resid)]

def nowcast(o, detalle=False):
    """Pronóstico del logaritmo de remesas de o+1 a o+H con lo que se conocería hoy."""
    idx = pd.period_range(o + 1, o + H, freq='M')
    tn, sn, _ = stl(L.NIC[:o])
    T, F = {}, {}
    for c in V:  # borde irregular: Honduras llega a o+19 y los otros dos a o+18
        t, _, r = stl(L[c][:o + H - (1 if c == 'HND' else 2)])
        g = t.diff().iloc[-3:].mean()
        while t.index[-1] < idx[-1]: t[t.index[-1] + 1] = t.iloc[-1] + g
        T[c], F[c] = t, r.reindex(t.index).fillna(0)
    T, F = pd.DataFrame(T), pd.DataFrame(F).mean(axis=1)
    m, mT = tn - tn.shift(12), T - T.shift(12)
    D = pd.concat([m.rename('y'), mT], axis=1).dropna()
    X = np.c_[np.ones(len(D)), D[V]]; b = np.linalg.lstsq(X, D.y, rcond=None)[0]
    u = D.y.iloc[-1] - X[-1] @ b
    gr = pd.Series(np.c_[np.ones(H), mT.loc[idx, V]] @ b + u * RHO ** np.arange(1, H + 1), index=idx)
    t = tn.copy()
    for p in idx: t[p] = t[p - 12] + gr[p]
    Z = pd.concat([L.NIC[:o].rename('y'), tn.rename('t'), sn.rename('s'), F.rename('f')], axis=1).dropna()
    c = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z[['t', 's', 'f']]], Z.y, rcond=None)[0]
    s = pd.Series([sn.iloc[-12 + k % 12] for k in range(H)], index=idx)
    y = pd.Series(np.c_[np.ones(H), t[idx], s, F[idx]] @ c, index=idx)
    if detalle:
        r2 = 1 - ((D.y - X @ b) ** 2).sum() / ((D.y - D.y.mean()) ** 2).sum()
        return y, dict(t=t, s=pd.concat([sn, s]), tv=T, b=b, c=c, u=u, r2=r2, n=len(D), sinf=pd.Series(np.c_[np.ones(H), t[idx], s, 0 * s] @ c, index=idx))
    return y

def suma(l): return np.log(np.exp(l).sum())
def objetivos(o, y):
    """Variación interanual de cada mes, de 2025, de 2026 y de 2026 contra 2024 (en log)."""
    z = pd.concat([L.NIC[:o], y]); a = lambda i, j: suma(z[o + i:o + j])
    return np.r_[[z[o + h] - z[o + h - 12] for h in range(1, H + 1)], a(-3, 8) - a(-15, -4), a(9, 20) - a(-3, 8), a(9, 20) - a(-15, -4)]

# ---- prueba en tiempo casi real
ORG = pd.period_range('2006-12', ULT - H, freq='M')
P, R, EL, base = [], [], [], []
for o in ORG:
    y = nowcast(o); real = L.NIC[o + 1:o + H]
    P.append(objetivos(o, y)); R.append(objetivos(o, real)); EL.append((real - y).values)
    ref = pd.Series([L.NIC[o - 11 + k % 12] + (k // 12 + 1) * (suma(L.NIC[o - 11:o]) - suma(L.NIC[o - 23:o - 12])) for k in range(H)], index=real.index)
    base.append((real - ref).values)
P, R, EL, base = map(np.array, (P, R, EL, base))

def cuantil(e, t):
    """Cuantil conformal: el orden (n + 1) t de los errores, hacia afuera en cada cola."""
    e, n = np.sort(e), len(e)
    k = np.ceil((n + 1) * t) if t > .5 else np.floor((n + 1) * t) if t < .5 else (n + 1) / 2
    return e[int(np.clip(k, 1, n)) - 1]

def cuantiles(j, centro):
    return np.array([centro + cuantil(R[:, j] - P[:, j], t) for t in TAUS])

def pdf_st(x, p):
    m, s, a, v = p; z = (x - m) / s
    return 2 / s * stats.t.pdf(z, v) * stats.t.cdf(a * z * np.sqrt((v + 1) / (v + z * z)), v + 1)

def ajustar(q):
    """t sesgada que mejor reproduce los cuantiles 5, 25, 75 y 95."""
    G = np.linspace(q[0] - 12 * (q[4] - q[0]), q[4] + 12 * (q[4] - q[0]), 8001); mejor = None; w = q[4] - q[0]
    def f(p):
        p = [p[0], np.exp(p[1]), p[2], 1 + np.exp(p[3])]
        C = np.cumsum(pdf_st(G, p)); C /= C[-1]
        return ((np.interp([.05, .25, .75, .95], C, G) - q[[0, 1, 3, 4]]) ** 2).sum() / w ** 2
    for a0, n0 in ((-2, 1), (0, 1), (2, 1), (1, -1), (2, -1), (5, -1)):
        r = optimize.minimize(f, [q[2], np.log((q[3] - q[1]) / 1.5), a0, n0], method='Nelder-Mead', bounds=[(None, None), (None, None), (-30, 30), (-4, 3.4)], options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10))
        if mejor is None or r.fun < mejor.fun: mejor = r
    p = mejor.x; return [p[0], np.exp(p[1]), p[2], 1 + np.exp(p[3])], mejor.fun ** .5

def truncar(par, q):
    G = np.linspace(min(q[0] - 3 * (q[4] - q[0]), 0), q[4] + 4 * (q[4] - q[0]), 40001); d = pdf_st(G, par); d /= d.sum()
    neg = d[G < 0].sum(); k = G >= 0; g, dd = G[k], d[k] / d[k].sum(); C = np.cumsum(dd)
    return neg, g, dd / (G[1] - G[0]), np.interp([.05, .25, .5, .75, .95], C, g)

yhat, det = nowcast(ULT, True)
idx = yhat.index
# la restricción sobre el punto central
libre = yhat.copy(); z = pd.concat([L.NIC[:ULT], yhat])
for p in idx: z[p] = max(z[p], z[p - 12])
yhat = z[idx]; px = objetivos(ULT, yhat)
pct = lambda v: (np.exp(v) - 1) * 100

dens = {}
for j, nom in [(i, str(idx[i])) for i in range(H)] + [(H, '2025'), (H + 1, '2026'), (H + 2, '2026/2024')]:
    q = cuantiles(j, px[j]); par, err = ajustar(q); neg, g, d, qt = truncar(par, q)
    dens[nom] = dict(punto=pct(px[j]), q=pct(qt), q_libre=pct(q), neg=neg, par=par, err=err, g=g, d=d)
# bandas de nivel
niv = np.array([[yhat.iloc[h] + cuantil(EL[:, h], t) for t in TAUS] for h in range(H)])
piso = np.array([L.NIC[ULT - 11 + h % 12] for h in range(H)])
niv = np.maximum(niv, piso[:, None])

# ---- cobertura fuera de muestra: en cada origen solo se usan errores ya conocidos
cob = {.9: [], .5: []}; fechas = []
for i, o in enumerate(ORG):
    k = i - H + 1
    if k < 48: continue
    fechas.append(o)
    for n, (a, b) in {.9: (.05, .95), .5: (.25, .75)}.items():
        lo, hi = np.quantile(EL[:k], [a, b], axis=0); cob[n].append((EL[i] >= lo) & (EL[i] <= hi))
fechas = pd.PeriodIndex(fechas); rec = fechas >= pd.Period('2020-05')
rm = lambda e: float(np.sqrt((e ** 2).mean()) * 100)
diag = dict(origenes=len(ORG), desde=str(ORG[0]), hasta=str(ORG[-1]), rmse=rm(EL), rmse_inercia=rm(base), medabs=float(np.median(abs(EL)) * 100), medabs_inercia=float(np.median(abs(base)) * 100),
    rmse_h=[rm(EL[:, a:b]) for a, b in ((0, 6), (6, 12), (12, 20))], rmse_h_inercia=[rm(base[:, a:b]) for a, b in ((0, 6), (6, 12), (12, 20))],
    cob90=float(np.mean(cob[.9]) * 100), cob50=float(np.mean(cob[.5]) * 100), cob90_reciente=float(np.array(cob[.9])[rec].mean() * 100), cob90_previa=float(np.array(cob[.9])[~rec].mean() * 100),
    r2=float(det['r2']), beta=det['b'].tolist(), gamma=det['c'].tolist(), brecha=float(det['u'] * 100), n=det['n'], meses_restringidos=int((yhat > libre + 1e-9).sum()))
nivel_pt = np.exp(yhat); tot = {}
for a in ('2025', '2026'):
    s = pd.concat([df.NIC[:ULT], nivel_pt]); tot[a] = float(s[a].sum())
b24, b25 = float(df.NIC['2024'].sum()), tot['2025']
r1 = lambda v: [round(float(x), 2) for x in np.ravel(v)]
def red(e):
    k = np.linspace(0, min(np.searchsorted(e['g'], np.log(1.75)), len(e['g']) - 1), 180).astype(int); x = pct(e['g'][k]); y = e['d'][k] / (1 + x / 100)
    return dict(punto=round(float(e['punto']), 2), q=r1(e['q']), q_libre=r1(e['q_libre']), neg=round(float(e['neg']) * 100, 1), x=r1(x), y=[round(float(v), 4) for v in y])
hist = df.NIC['2018':ULT]
sal = dict(calculado=pd.Timestamp.now().strftime('%Y-%m-%d'), ultimo=str(ULT), historia=dict(desde=str(hist.index[0]), v=r1(hist), t=r1(np.exp(det['t'][hist.index]))),
    meses=[str(p) for p in idx], punto=r1(nivel_pt), tendencia=r1(np.exp(det['t'][idx])), bandas=[r1(np.exp(n)) for n in niv],
    dens={k: red(v) for k, v in dens.items()},
    total=dict(t2024=round(b24, 1), t2025=round(tot['2025'], 1), t2026=round(tot['2026'], 1),
               b2025=r1(b24 * (1 + dens['2025']['q'] / 100)), b2026=r1(b24 * (1 + dens['2026/2024']['q'] / 100))), diag=diag)
if __name__ == '__main__':
    (RAIZ / 'remesas-nicaragua/datos.json').write_text(json.dumps(sal, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(diag, indent=0)); print(sal['total'])
    print(pd.DataFrame(dict(libre=np.exp(libre), punto=nivel_pt, yoy=[dens[str(p)]['punto'] for p in idx], q05=np.exp(niv[:, 0]), q95=np.exp(niv[:, 4]))).round(1).to_string())
    for k in ('2025-05', '2025-11', '2026-01', '2026-06', '2026-10', '2025', '2026', '2026/2024'): e = dens[k]; print(k, round(e['punto'], 1), 'trunc', np.round(e['q'], 1), 'libre', np.round(e['q_libre'], 1), 'neg', round(e['neg'], 3), 'err', round(e['err'], 3), np.round(e['par'], 2))
    print('vecinos yoy tendencia', pct((det['tv'] - det['tv'].shift(12)).loc[idx]).round(1).iloc[::3].to_string())
