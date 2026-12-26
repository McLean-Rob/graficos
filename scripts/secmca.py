"""Descarga series públicas de la SECMCA y las guarda en datos/."""
import datetime, json, pathlib, time, urllib.request

BASE = 'https://secmca-api.secmca.org/simafir_api/ws/public/v1/'
PAISES = 'NIC+CRI+GTM+HND+SLV+DOM'
SALIDA = pathlib.Path('datos')
SERIES = {  # archivo: (variable, unidad, frecuencia)
    'inflacion': ('314', 'PT', 'M'),
    'tasa_politica': ('170', 'PT', 'M'),
}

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

def guardar(nombre, d):
    (SALIDA / nombre).write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding='utf-8')

SALIDA.mkdir(exist_ok=True)
hoy = datetime.date.today().strftime('%d-%m-%Y')
fallas = []
cat = pedir('tema')
if cat: guardar('catalogo.json', cat)
else: fallas.append('catalogo')
for nombre, (v, u, f) in SERIES.items():
    d = pedir(f'obtenerDatos/porCriterio/{PAISES}/{v}/{u}/{f}?startPeriod=01-01-2015&endPeriod={hoy}&formato=json')
    if d: guardar(nombre + '.json', d)
    else: fallas.append(nombre)  # se conserva el archivo anterior
    time.sleep(1)
print('Fallas:', fallas or 'ninguna')
if len(fallas) > len(SERIES): raise SystemExit(1)
