"""Adaptación local del Colab actualizado de 35 celdas, incluidos B, C y D.
Gradio queda en el notebook de referencia; la interfaz externa utiliza Flask.
"""
import copy
import hashlib
import inspect
import json
import re
import platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, log_loss, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'sms_spam_collection.csv'
CACHE = ROOT / 'resultados'
SEMILLA = 42
VERSION = 'final-jose-35-celdas-v1'
TITULOS = ['Conocer los datos', 'Limpiar y normalizar', 'Separar los conjuntos',
           'Representar con TF-IDF', 'Entrenar Naive Bayes', 'Entrenar la red neuronal',
           'Evaluar los modelos', 'Interpretar y experimentar', 'Conclusiones', 'Recomendaciones']
DESCRIPCIONES = [
 'El dataset ya está incluido en el proyecto. Leemos el archivo real para conocer sus mensajes y etiquetas.',
 'Quitamos repeticiones y uniformamos el texto. Evitamos evaluar mensajes idénticos a los utilizados para aprender.',
 'Separamos aprendizaje, validación y prueba. La prueba permanece reservada hasta la evaluación final.',
 'Convertimos palabras y pares de palabras en pesos numéricos. El vocabulario aprende solo del entrenamiento.',
 'Un modelo probabilístico aprende qué términos se relacionan con ham y spam.',
 'Dos capas ocultas aprenden por épocas. Validación permite seleccionar la mejor red sin consultar la prueba.',
 'Calculamos tres métricas sobre mensajes reservados y comprobamos los aciertos y errores con matrices de confusión.',
 'Relacionamos los resultados con sus límites y utilizamos los modelos entrenados para analizar un mensaje propio.',
 'Conclusiones del proyecto · Universidad Internacional de las Américas · Grupo 4',
 'Recomendaciones del proyecto · Universidad Internacional de las Américas · Grupo 4'
]

def normalizar(texto):
    return re.sub(r'\s+', ' ', texto.lower()).strip()

class Experimento:
    def __init__(self, emitir=None):
        self.emitir = emitir or (lambda **x: None)
        self.paneles = []
        self.modelos = {}
        self.historial = {'entrenamiento': [], 'validacion': []}
        self.fecha = datetime.now(timezone.utc).isoformat()

    def datos(self):
        self.df = pd.read_csv(DATA)
        if not {'message', 'label'}.issubset(self.df.columns):
            raise ValueError('El archivo debe incluir las columnas message y label.')
        counts = self.df['label'].value_counts().to_dict()
        return {'cards': [{'label': 'Mensajes originales', 'value': len(self.df)},
                          {'label': 'Columnas', 'value': len(self.df.columns)},
                          {'label': 'Valores ausentes', 'value': int(self.df[['message','label']].isna().sum().sum())}],
                'distribution': counts,
                'samples': self.df[['label', 'message']].head(4).to_dict('records'),
                'note': 'Lectura real del CSV incluido. No hay carga manual ni resultados simulados.'}

    def limpiar(self):
        datos = self.df[['message', 'label']].dropna().copy()
        datos['label'] = datos['label'].astype(str).str.strip().str.lower()
        if set(datos['label'].unique()) != {'ham', 'spam'}:
            raise ValueError('Se esperan exactamente las etiquetas ham y spam.')
        antes = len(datos)
        datos = datos.drop_duplicates().copy()
        exactos = antes - len(datos)
        datos['texto'] = datos['message'].astype(str).apply(normalizar)
        datos = datos[datos['texto'] != ''].copy()
        conflictos = datos.groupby('texto')['label'].nunique()
        if (conflictos > 1).any():
            raise ValueError('Un mismo texto tiene etiquetas contradictorias. Revisar el dataset.')
        antes_normalizados = len(datos)
        datos = datos.drop_duplicates(subset='texto').reset_index(drop=True)
        self.datos_limpios = datos
        self.datos_limpios['objetivo'] = datos['label'].map({'ham': 0, 'spam': 1})
        return {'cards': [{'label':'Duplicados originales', 'value':exactos},
                          {'label':'Duplicados adicionales', 'value':antes_normalizados - len(datos)},
                          {'label':'Mensajes finales', 'value':len(datos)}],
                'before': str(self.df['message'].iloc[0]), 'after': str(datos['texto'].iloc[0]),
                'note':f'Dataset ampliado: {len(self.df):,} registros de entrada y {len(datos):,} mensajes únicos después de limpiar. Ham = 0; spam = 1. Las cifras se calculan a partir del CSV actual.'}

    def separar(self):
        datos = self.datos_limpios
        X_desarrollo, self.X_prueba, y_desarrollo, self.y_prueba = train_test_split(
            datos['texto'], datos['objetivo'], test_size=0.20, random_state=SEMILLA, stratify=datos['objetivo'])
        self.X_entrena, self.X_val, self.y_entrena, self.y_val = train_test_split(
            X_desarrollo, y_desarrollo, test_size=0.15, random_state=SEMILLA, stratify=y_desarrollo)
        assert set(self.X_entrena).isdisjoint(set(self.X_prueba))
        assert set(self.X_val).isdisjoint(set(self.X_prueba))
        assert set(self.X_entrena).isdisjoint(set(self.X_val))
        filas = [{'Conjunto': n, 'Mensajes':len(y), 'Ham':int((y == 0).sum()), 'Spam':int((y == 1).sum())}
                 for n,y in [('Entrenamiento',self.y_entrena),('Validación',self.y_val),('Prueba',self.y_prueba)]]
        return {'table': filas, 'split': [len(self.y_entrena),len(self.y_val),len(self.y_prueba)],
                'note':'Aproximadamente 68 % aprende, 12 % valida y 20 % prueba. La validación es el 15 % del 80 % de desarrollo, como en la celda 20. Estratificación conserva las categorías; random_state=42 fija la separación.'}

    def vectorizar(self):
        self.vectorizador = TfidfVectorizer(max_features=5000, ngram_range=(1,2), sublinear_tf=True, dtype=np.float32)
        self.A = self.vectorizador.fit_transform(self.X_entrena)
        self.V = self.vectorizador.transform(self.X_val)
        self.T = self.vectorizador.transform(self.X_prueba)
        fila = self.A.getrow(0)
        indices = np.argsort(fila.data)[::-1][:10]
        nombres = self.vectorizador.get_feature_names_out()
        terminos = [{'Término':str(nombres[fila.indices[i]]),'Peso TF-IDF':round(float(fila.data[i]),4)} for i in indices]
        return {'cards':[{'label':'Mensajes de entrenamiento','value':self.A.shape[0]},
                         {'label':'Características','value':self.A.shape[1]},
                         {'label':'Formato','value':'Matriz dispersa'}],
                'table':terminos, 'example':str(self.X_entrena.iloc[0]),
                'note':'Ejemplo real de pesos del primer mensaje de entrenamiento. No son una explicación causal de las predicciones. Esta etapa usa TF-IDF; el tokenizador y padding del primer avance se conservan en originales/, pero no alimentan estos modelos.'}

    def naive_bayes(self):
        modelo = MultinomialNB(alpha=0.5)
        modelo.fit(self.A, self.y_entrena)
        self.modelos['Naive Bayes'] = modelo
        return {'cards':[{'label':'Algoritmo','value':'MultinomialNB'}, {'label':'Suavizado α','value':'0,5'},
                         {'label':'Estado','value':'Entrenado'}],
                'note':'fit() aprende de las características TF-IDF y las etiquetas. Todavía no hemos evaluado el conjunto de prueba.'}

    def red_neuronal(self):
        red = MLPClassifier(hidden_layer_sizes=(32,16), activation='relu', solver='adam',
                            alpha=0.001, batch_size=64, learning_rate_init=0.001, random_state=SEMILLA, shuffle=True)
        mejor_perdida = float('inf')
        sin_mejora = 0
        historial = {'entrenamiento':[], 'validacion':[]}
        for epoca in range(1,81):
            red.partial_fit(self.A, self.y_entrena, classes=np.array([0,1]))
            perdida_val = log_loss(self.y_val, red.predict_proba(self.V), labels=[0,1])
            historial['entrenamiento'].append(float(red.loss_))
            historial['validacion'].append(float(perdida_val))
            if perdida_val < mejor_perdida - 0.0001:
                mejor_perdida = perdida_val
                mejor_red = copy.deepcopy(red)
                mejor_epoca = epoca
                sin_mejora = 0
            else:
                sin_mejora += 1
            self.emitir(epoch=epoca, train=float(red.loss_), validation=float(perdida_val), best=mejor_epoca)
            if sin_mejora >= 8:
                break
        self.modelos['Red neuronal MLP'] = mejor_red
        self.historial = historial
        self.mejor_epoca = mejor_epoca
        return {'cards':[{'label':'Épocas ejecutadas','value':epoca}, {'label':'Época seleccionada','value':mejor_epoca},
                         {'label':'Capas ocultas','value':'32 → 16'}], 'history':historial, 'best':mejor_epoca,
                'note':'Detención temprana: paciencia de 8 épocas, mejora mínima 0,0001 y máximo 80. Se restaura la mejor red. La pérdida de entrenamiento incluye regularización y promedios por lotes; no es idéntica a la cantidad medida en validación.'}

    def evaluar(self):
        metricas, matrices = [], {}
        for nombre,modelo in self.modelos.items():
            pred = modelo.predict(self.T)
            metricas.append({'Modelo':nombre, 'Exactitud':float(accuracy_score(self.y_prueba,pred)),
                             'Precisión spam':float(precision_score(self.y_prueba,pred,pos_label=1,zero_division=0)),
                             'Recall spam':float(recall_score(self.y_prueba,pred,pos_label=1,zero_division=0))})
            matrices[nombre] = confusion_matrix(self.y_prueba,pred,labels=[0,1]).tolist()
        self.metricas = metricas
        self.matrices = matrices
        ganadores = []
        for clave in ['Exactitud', 'Precisión spam', 'Recall spam']:
            mejor = max(fila[clave] for fila in metricas)
            nombres = [fila['Modelo'] for fila in metricas if fila[clave] == mejor]
            ganadores.append({'Métrica':clave, 'Mejor resultado':' / '.join(nombres), 'Valor':f'{mejor:.2%}'})
        base = float(accuracy_score(self.y_prueba,np.zeros(len(self.y_prueba),dtype=int)))
        return {'metrics':metricas,'matrices':matrices,'baseline':base,'winners':ganadores,
                'note':'Exactitud: aciertos totales. Precisión: qué parte de las alertas de spam son correctas. Recall: qué parte del spam real detectamos. Spam = clase positiva. La referencia siempre ham tiene recall de spam igual a cero.'}

    def interpretar(self):
        observaciones = []
        for nombre,m in self.matrices.items():
            tn,fp,fn,tp = m[0][0],m[0][1],m[1][0],m[1][1]
            observaciones.append(f'{nombre}: detectó {tp} mensajes spam, dejó pasar {fn} y marcó {fp} mensajes legítimos como spam. Cometió {fp+fn} errores en total.')
        return {'observations':observaciones,
                'limits':['La evaluación utiliza una sola partición del dataset; no demuestra desempeño universal.',
                          'El dataset reúne mensajes en inglés y español; no se han calculado métricas separadas por idioma ni sobre un corpus externo.',
                          'Se clasifican ham y spam. No existe una categoría independiente de phishing.',
                          'TF-IDF representa términos; los modelos pueden fallar con vocabulario o mensajes muy diferentes.',
                          'La limpieza evita duplicados normalizados exactos, pero pueden quedar textos muy parecidos.'],
                'note':'Ahora podemos escribir un mensaje nuevo sin volver a entrenar. Se reutilizan los dos modelos y el mismo vectorizador.'}

    def cierre(self):
        mejor = max(self.metricas, key=lambda fila: fila['Recall spam'])
        return {'closing':True,
                'conclusions':[
                    'Se integró un sistema de PLN con TF-IDF, Naive Bayes y una red neuronal MLP para comparar mensajes legítimos y spam.',
                    f"En esta ejecución, {mejor['Modelo']} obtuvo el mayor recall de spam: {mejor['Recall spam']:.2%}. La comparación utiliza los mismos {len(self.y_prueba):,} mensajes de prueba para ambos modelos.",
                    'La interfaz permite comparar métricas y predicciones. Los resultados describen este conjunto de prueba y no garantizan la seguridad de un mensaje.'
                ],
                'recommendations':[
                    'Ampliar y documentar los datos con mensajes reales autorizados; evaluar inglés y español por separado y con ejemplos externos.',
                    'Revisar falsos positivos y negativos, evitar textos casi duplicados entre conjuntos y validar con nuevas particiones.',
                    'Reentrenar cuando cambien los datos y revisar manualmente los desacuerdos. Un despliegue público requiere configuración y mantenimiento propios.'
                ], 'metrics':self.metricas}

    def conclusiones(self):
        return {'closing':True, 'kind':'conclusions', 'items':self.cierre()['conclusions']}

    def recomendaciones(self):
        return {'closing':True, 'kind':'recommendations', 'items':[
            'Ampliar y documentar los datos con mensajes reales autorizados; evaluar inglés y español por separado y con ejemplos externos.',
            'Revisar falsos positivos y negativos, evitar textos casi duplicados entre conjuntos y validar con nuevas particiones.',
            'Reentrenar cuando cambien los datos y revisar manualmente los desacuerdos. Un despliegue público requiere configuración y mantenimiento propios.'
        ]}

    def avanzar(self, indice):
        funcion = [self.datos,self.limpiar,self.separar,self.vectorizar,self.naive_bayes,self.red_neuronal,self.evaluar,self.interpretar,self.conclusiones,self.recomendaciones][indice]
        with threadpool_limits(limits=2):
            resultado = funcion()
        panel = {'index':indice,'title':TITULOS[indice],'description':DESCRIPCIONES[indice],
                 'code':inspect.getsource(funcion), 'result':resultado}
        self.paneles.append(panel)
        return panel

    def predecir(self, mensaje):
        if not isinstance(mensaje,str) or not mensaje.strip():
            raise ValueError('Escribí un mensaje antes de analizar.')
        if len(mensaje)>10000:
            raise ValueError('El mensaje debe tener como máximo 10.000 caracteres.')
        if len(self.modelos)!=2:
            raise ValueError('Primero completá el entrenamiento de los dos modelos.')
        texto = normalizar(mensaje)
        entrada = self.vectorizador.transform([texto])
        if entrada.nnz == 0:
            raise ValueError('El mensaje no contiene términos del vocabulario aprendido. Probá otra oración en español o inglés.')
        with threadpool_limits(limits=2):
            resultados = [{'Modelo':nombre, 'Clasificación':'Spam' if int(modelo.predict(entrada)[0])==1 else 'Ham'}
                          for nombre,modelo in self.modelos.items()]
        clases = [fila['Clasificación'] for fila in resultados]
        coinciden = clases[0] == clases[1]
        comparacion = (f'Ambos modelos coinciden en la clasificación del mensaje como {clases[0]}.'
                       if coinciden else 'Los modelos presentan resultados diferentes. Se recomienda revisar el mensaje manualmente.')
        return {'normalized':texto,'predictions':resultados,'agreement':coinciden,'comparison':comparacion}

    def guardar(self):
        CACHE.mkdir(exist_ok=True)
        meta = {'version':VERSION,'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,
                'pandas':pd.__version__,'dataset':hashlib.sha256(DATA.read_bytes()).hexdigest()}
        # Archivos locales creados por esta aplicación; nunca se aceptan modelos subidos.
        joblib.dump({'models':self.modelos,'vectorizer':self.vectorizador,'panels':self.paneles,
                     'date':self.fecha,'meta':meta},CACHE/'ultima_ejecucion.tmp',compress=3)
        (CACHE/'ultima_ejecucion.tmp').replace(CACHE/'ultima_ejecucion.joblib')
        (CACHE/'resumen.json').write_text(json.dumps({'date':self.fecha,'meta':meta,'panels':self.paneles},ensure_ascii=False,indent=2),encoding='utf-8')

    @classmethod
    def cargar(cls):
        archivo = CACHE/'ultima_ejecucion.joblib'
        if not archivo.exists():
            raise ValueError('Todavía no hay una ejecución guardada. Ejecutá primero el experimento completo.')
        resumen = json.loads((CACHE/'resumen.json').read_text(encoding='utf-8'))
        meta = resumen['meta']
        actual = {'version':VERSION,'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,
                  'pandas':pd.__version__,'dataset':hashlib.sha256(DATA.read_bytes()).hexdigest()}
        if meta != actual:
            raise ValueError('Cambió la versión de la aplicación, el entorno o el dataset. Presioná Iniciar análisis y completá las diez etapas para regenerar los modelos.')
        guardado = joblib.load(archivo)
        obj = cls()
        obj.modelos,obj.vectorizador = guardado['models'],guardado['vectorizer']
        obj.paneles,obj.fecha = guardado['panels'],guardado['date']
        # Separar el cierre anterior al recuperar una ejecución de nueve etapas.
        # Se conservan los modelos y las métricas, sin volver a entrenar.
        if len(obj.paneles) == 9 and obj.paneles[8]['result'].get('closing'):
            cierre_anterior = obj.paneles.pop()
            for indice, tipo in [(8,'conclusions'), (9,'recommendations')]:
                obj.paneles.append({'index':indice, 'title':TITULOS[indice],
                    'description':DESCRIPCIONES[indice], 'code':'',
                    'result':{'closing':True, 'kind':tipo,
                              'items':cierre_anterior['result'][tipo]}})
        return obj
