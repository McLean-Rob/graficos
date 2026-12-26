"""Descarga series mensuales públicas de la SECMCA y las guarda en datos/secmca.json."""
import datetime, json, pathlib, sys, time, urllib.request

BASE = 'https://secmca-api.secmca.org/simafir_api/ws/public/v1/'
PAISES = ['NIC', 'CRI', 'GTM', 'HND', 'SLV', 'DOM', 'PAN']
DESDE = 2014
ARCHIVO = pathlib.Path('datos/secmca.json')
SERIES = {  # clave: (variable, unidad)
    'imae': ('444', 'PT'),        # IMAE, variación interanual
    'inflacion': ('314', 'PT'),   # IPC, variación interanual
    'tasa': ('170', 'PT'),        # tasa de política monetaria
    'remesas': ('110', 'USD'),    # ingreso mensual de remesas
    'rin': ('109', 'USD'),        # reservas internacionales netas del banco central
    'cambio': ('232', 'XDC_USD'), # tipo de cambio de compra, promedio del mes
}
hoy = datetime.date.today()

def pedir(ruta):
    r = urllib.request.Request(BASE + ruta, headers={
        'User-Agent': 'graficos-McLean-Rob (https://github.com/McLean-Rob/graficos)',
        'Accept': 'application/json'})
    for i in range(3):
        try:
            with urllib.request.urlopen(r, timeout=60) as f:
                return json.load(f)
        except Exception as e:
            print(ruta, 'intento', i + 1, e)
            time.sleep(5)

def ordenar(crudo):
    """Una lista de valores por país, un lugar por mes desde enero de DESDE."""
    n = (hoy.year - DESDE) * 12 + hoy.month
    series, meta = {}, {}
    for s in crudo:
        for o in s['observacion']:
            m = o.get('metadata') or {}
            aj, esc = m.get('ajusteEstacional', 'N'), m.get('escala')
            info = f"{aj}|{esc}|{s.get('descripcion')}|{s.get('unidad')}"
            meta.setdefault(s['pais'], {}).setdefault(info, 0)
            meta[s['pais']][info] += 1
            if aj != 'N' or s['pais'] not in PAISES or o.get('valor') is None:
                continue
            _, mes, anno = map(int, o['periodo'].split('-'))
            i = (anno - DESDE) * 12 + mes - 1
            if 0 <= i < n:
                series.setdefault(s['pais'], [None] * n)[i] = round(float(o['valor']), 4)
    return series, meta

previo = json.loads(ARCHIVO.read_text()) if ARCHIVO.exists() else {'series': {}, 'meta': {}}
nuevo = {'desde': DESDE, 'series': {}, 'meta': {}}
fallas = []
for clave, (v, u) in SERIES.items():
    d = pedir(f"obtenerDatos/porCriterio/{'+'.join(PAISES)}/{v}/{u}/M?startPeriod=01-01-{DESDE}&endPeriod={hoy:%d-%m-%Y}&formato=json")
    try:
        s, m = ordenar(d)
        assert s
    except Exception as e:  # si algo falla se conserva lo anterior
        fallas.append(clave); print(clave, repr(e))
        s, m = previo['series'].get(clave), previo['meta'].get(clave)
    if s: nuevo['series'][clave], nuevo['meta'][clave] = s, m
    time.sleep(1)
# Historia larga de remesas para el modelo de Nicaragua (AAAA-MM: millones de dólares)
d = pedir(f"obtenerDatos/porCriterio/NIC+HND+GTM+SLV/110/USD/M?startPeriod=01-01-2000&endPeriod={hoy:%d-%m-%Y}&formato=json")
if d:
    rem = {s['pais']: {f"{o['periodo'][6:]}-{o['periodo'][3:5]}": round(float(o['valor']), 4)
                       for o in s['observacion'] if o.get('valor') is not None} for s in d}
    if len(rem) == 4:
        pathlib.Path('datos/remesas.json').write_text(json.dumps(rem, separators=(',', ':'), sort_keys=True), encoding='utf-8')
print('Fallas:', fallas or 'ninguna')
if {k: previo.get(k) for k in nuevo} != nuevo:
    nuevo['actualizado'] = hoy.isoformat()
    ARCHIVO.parent.mkdir(exist_ok=True)
    ARCHIVO.write_text(json.dumps(nuevo, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
if len(fallas) == len(SERIES): sys.exit(1)
