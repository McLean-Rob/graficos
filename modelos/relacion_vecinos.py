"""Relación entre las remesas de Nicaragua y las de Honduras, Guatemala y El Salvador por franjas de tiempo.

Mide la correlación de la variación interanual del acumulado móvil de 12 meses, con y sin rezago,
y compara fuera de muestra (orígenes de enero de 2024 a marzo de 2025) distintas ventanas de estimación.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
RAIZ = pathlib.Path(__file__).resolve().parents[1]; P = pd.Period
raw = json.loads((RAIZ / 'datos/remesas.json').read_text())
df = pd.DataFrame({c: pd.Series(v) for c, v in raw.items()}); df.index = pd.PeriodIndex(df.index, freq='M'); df = df.sort_index()
df['VEC'] = df[['HND', 'GTM', 'SLV']].sum(axis=1, min_count=3)
S = df.rolling(12).sum(); g = np.log(S / S.shift(12)); FIN = g.NIC.last_valid_index()
rng = lambda a, b: pd.period_range(a, b, freq='M')
def corr(a, b, k=0, c='VEC'): i = rng(a, b); return float(g.NIC.reindex(i).corr(g[c].shift(k).reindex(i)))
def mejor(a, b): c = {k: corr(a, b, k) for k in range(13)}; k = max(c, key=c.get); return k, c[k]
def proy(o, a, H, k=None):
    k = mejor(a, o)[0] if k is None else k; x = g.VEC.shift(k); i = rng(a, o)
    d = pd.DataFrame({'x': x.reindex(i), 'y': g.NIC.reindex(i)}).dropna(); b = np.polyfit(d.x, d.y, 1); u = d.y.iloc[-1] - np.polyval(b, d.x.iloc[-1])
    return pd.Series([np.polyval(b, x[p]) + u * .9 ** (j + 1) for j, p in enumerate(rng(o + 1, o + H))], index=rng(o + 1, o + H))
# modelo publicado, sin correr su prueba completa
src = (RAIZ / 'modelos/nowcast_remesas.py').read_text(); ns = {'__file__': str(RAIZ / 'modelos/nowcast_remesas.py'), '__name__': 'x'}
exec(src[:src.index('def suma(l)')], ns)
def publicado(o, H):
    y = ns['nowcast'](o); z = np.exp(pd.concat([ns['L'].NIC[:o], y])).rolling(12).sum(); return np.log(z / z.shift(12)).reindex(rng(o + 1, o + H))
ini = str(g.NIC.first_valid_index()); E = {}
for o in rng('2024-01', FIN - 1):
    H = min(12, (FIN - o).n); real = g.NIC.reindex(rng(o + 1, o + H))
    for n, f in {'publicado': publicado(o, H), 'toda': proy(o, ini, H), '2021': proy(o, '2021-01', H), '2022': proy(o, '2022-01', H), '2023': proy(o, '2023-01', H), 'inercia': real * 0 + g.NIC[o]}.items():
        E.setdefault(n, []).append((np.exp(f - real) - 1) * 100)
rmse = {n: round(float((pd.concat(v) ** 2).mean() ** .5), 1) for n, v in E.items()}
F = str(FIN); fr = [(ini, '2007-12'), ('2008-01', '2010-12'), ('2011-01', '2014-12'), ('2015-01', '2019-12'), ('2020-01', '2021-12'), ('2022-01', F), ('2023-01', F), (ini, F)]
tabla = [dict(desde=a, hasta=b, n=len(rng(a, b)), c=round(corr(a, b), 2), paises=[round(corr(a, b, 0, x), 2) for x in ('HND', 'GTM', 'SLV')], k=mejor(a, b)[0], ck=round(mejor(a, b)[1], 2)) for a, b in fr]
v = g.VEC.dropna(); d0 = P('2015-01'); pct = lambda s: [None if pd.isna(x) else round((float(np.exp(x)) - 1) * 100, 2) for x in s]
i = rng(d0, v.index[-1]); est = publicado(FIN, 20)
sal = dict(desde=str(d0), vec=pct(g.VEC.reindex(i)), nic=pct(g.NIC.reindex(i)), est=pct(est.reindex(i)), tabla=tabla, rmse=rmse)
(RAIZ / 'remesas-nicaragua/relacion.json').write_text(json.dumps(sal, separators=(',', ':')))
print(pd.DataFrame(tabla).to_string()); print(rmse, i[-1])
