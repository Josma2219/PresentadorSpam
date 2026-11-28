"""Servidor local del presentador. Iniciar con python app.py."""
import threading
import uuid
import json
from pathlib import Path
from datetime import datetime, timezone
from flask import Flask, jsonify, render_template, request
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from experimento import Experimento, TITULOS, DESCRIPCIONES

app = Flask(__name__)
app.json.sort_keys = False
app.config['MAX_CONTENT_LENGTH'] = 65536
runs = {}
lock = threading.RLock()
compute_lock = threading.Lock()
CELDAS = json.loads((Path(__file__).parent/'originales'/'mapa_celdas.json').read_text(encoding='utf-8'))
REFERENCIAS = [[6,1,2,3], [19,4,5,7,8,9], [19,20], [20], [21], [22,27],
               [31,23,24,25,26,28,32], [33,29], [], []]

def referencia(indice):
    return {'cells':[CELDAS[n-1] for n in REFERENCIAS[indice]],
            'source_note':'Adaptación local del código de Colab. Las referencias usan los números CELDA escritos en el notebook actualizado; los gráficos se dibujan en la interfaz externa.'}


def fragmento(indice):
    if indice >= 8:
        return ''
    import inspect
    metodo = [Experimento.datos,Experimento.limpiar,Experimento.separar,Experimento.vectorizar,
              Experimento.naive_bayes,Experimento.red_neuronal,Experimento.evaluar,Experimento.interpretar][indice]
    # Fragmentos del código que se ejecuta, extraídos del archivo Python real.
    source = inspect.getsource(metodo)
    source = source.split("        return {")[0]
    if indice == 7:
        source = inspect.getsource(Experimento.predecir)
    return highlight(source,PythonLexer(),HtmlFormatter(cssclass='highlight'))

@app.get('/')
def index():
    return render_template('index.html',steps=TITULOS)

@app.post('/api/runs')
def create_run():
    payload = request.get_json(silent=True) or {}
    mode = payload.get('mode','live')
    try:
        exp = Experimento.cargar() if mode == 'saved' else Experimento()
    except (ValueError,OSError) as e:
        return jsonify(error=str(e)),400
    with lock:
        if any(r['busy'] for r in runs.values()):
            return jsonify(error='Hay una etapa en ejecución. Esperá a que termine.'),409
        # Presentador local de un solo equipo: conservar la sesión actual.
        runs.clear()
        rid = uuid.uuid4().hex
        runs[rid] = {'experiment':exp,'busy':False,'error':None,'completed':-1,
                     'panels':[],'epochs':[],'mode':mode,'date':exp.fecha}
    return jsonify(id=rid,mode=mode,date=exp.fecha)

@app.get('/api/runs/<rid>')
def state(rid):
    with lock:
        r = runs.get(rid)
        if r is None:return jsonify(error='La sesión ya no existe. Volvé a la portada e iniciá de nuevo.'),404
        return jsonify({k:r[k] for k in ['busy','error','completed','panels','epochs','mode','date']})

@app.post('/api/runs/<rid>/advance')
def advance(rid):
    with lock:
        r = runs.get(rid)
        if r is None:return jsonify(error='Sesión no encontrada.'),404
        if r['busy']:return jsonify(error='La etapa actual sigue ejecutándose.'),409
        if r['error']:return jsonify(error='La ejecución falló. Iniciá una nueva desde la portada.'),409
        i = r['completed']+1
        if i>=len(TITULOS):return jsonify(error='El recorrido ya está completo.'),409
        r['busy']=True
    def execute():
        try:
            if r['mode']=='saved':
                panel=r['experiment'].paneles[i]
            else:
                def emitir(**epoch):
                    with lock:r['epochs'].append(epoch)
                r['experiment'].emitir=emitir
                with compute_lock:
                    panel=r['experiment'].avanzar(i)
                    if i==len(TITULOS)-1:r['experiment'].guardar()
            with lock:
                r['panels'].append(panel)
                r['completed']=i
        except Exception as e:
            app.logger.exception('Error al ejecutar la etapa %s',i)
            with lock:r['error']=f'No se pudo completar la etapa: {e}'
        finally:
            with lock:r['busy']=False
    threading.Thread(target=execute,daemon=True).start()
    return jsonify(index=i,title=TITULOS[i],description=DESCRIPCIONES[i],code_html=fragmento(i),**referencia(i)),202

@app.get('/api/code/<int:i>')
def code(i):
    if i<0 or i>=len(TITULOS):return jsonify(error='Etapa no encontrada.'),404
    return jsonify(code_html=fragmento(i),**referencia(i))

@app.post('/api/runs/<rid>/predict')
def predict(rid):
    with lock:
        r=runs.get(rid)
        if not r:return jsonify(error='Iniciá el experimento primero.'),404
        if r['busy']:return jsonify(error='Esperá a que termine la etapa en ejecución.'),409
        if r['completed']<7:return jsonify(error='Completá el recorrido para analizar un mensaje propio.'),409
    try:
        resultado=r['experiment'].predecir((request.get_json(silent=True) or {}).get('message'))
        return jsonify(resultado)
    except ValueError as e:return jsonify(error=str(e)),400

@app.get('/api/health')
def health():return jsonify(status='ok')

if __name__=='__main__':
    print('\nPresentador Spam UIA → http://127.0.0.1:5000\nPara cerrar: Ctrl+C\n')
    app.run(host='127.0.0.1',port=5000,debug=False,threaded=True)
