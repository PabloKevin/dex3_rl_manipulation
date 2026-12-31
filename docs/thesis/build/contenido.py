"""Contenido de la tesis. Entrega 1: preliminares, capítulos 1 y 2, y esqueleto del resto."""
from lxml import etree
import copy, json, os, re, sys
from docx.oxml.ns import qn
from docx.shared import Cm
from lib import Tesis
import cap3_control
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = HERE + "/figuras/"

# ── cambios mínimos del planteamiento: (antes, después, motivo) ──
CAMBIOS = [("(Anthropic, 2026)", "(Anthropic, 2026b)", "Se agregó otra referencia de Anthropic del mismo año (Claude Code), y APA distingue ambas con letras."),
    
 ("Con lo cual, las políticas de aprendizaje por refuerzo que se entrenarán en simulación, esperan ser implementadas en el robot real para verificar su interacción con el mundo real.",
  "Por ello, una versión de las políticas de aprendizaje por refuerzo entrenadas en simulación pudo ser implementada en el robot real para verificar su interacción con el mundo real.",
  "El futuro ya no corresponde. Se dice \"una versión\" porque el robot ejecutó una política anterior a la del sistema final."),
 ("El éxito de esta propuesta no solo validará la continuidad de una línea de investigación local en la UTEC, sino que proporcionará herramientas tecnológicas capaces de aumentar",
  "Esta propuesta no solo da continuidad a una línea de investigación local en la UTEC, sino que proporciona herramientas tecnológicas orientadas a aumentar",
  "El futuro ya no corresponde. \"Capaces de\" pasa a \"orientadas a\" porque el efecto sobre la producción no se midió."),
 ("(Yamaguchi & Atkeson, 2019)", "(Yamaguchi y Atkeson, 2019)", "Conjunción en español dentro del texto (pendiente 4 de la guía)."),
 ("Newport Shropshire", "Newport, Shropshire", "Faltaba la coma."),
 ("el 66% del", "el 66 % del", "Espacio antes del signo, como en el resto del documento."),
 ("(NFU, 2022; Nie", "(National Farmers' Union [NFU], 2022; Nie", "La sigla se desarrolla en su primera mención."),
 ("(Unitree Robotics, s.f.-a)", "(Unitree Robotics, s.f.-b)", "APA 7 ordena por título las obras sin fecha del mismo autor."),
]
# comas que separaban elementos de la misma oración; la redacción de los objetivos no cambia
OBJ = [("refuerzo profundo, para que", "refuerzo profundo para que"), ("Implementar en hardware, el controlador", "Implementar en hardware el controlador")]
VIABLE = "El problema es, además, factible de estudiar con los medios disponibles: programas de simulación sin costo de licencia, una computadora portátil con unidad gráfica y acceso al robot del laboratorio de Harper Adams University. También es vulnerable en sentido metodológico, es decir, puede modificarse mediante la intervención, porque cada cambio de diseño se ensaya sobre los mismos árboles simulados y su efecto se mide. Su valor teórico reside en aportar evidencia sobre qué fases de una manipulación con contacto conviene aprender y cuáles programar, y sobre cómo influye en los resultados la información que recibe el controlador."

def plain(p): return "".join(t.text or "" for t in p.iter(qn("w:t")))
def markup(p):
    out = []
    for r in p.iter(qn("w:r")):
        t = "".join(x.text or "" for x in r.findall(qn("w:t")))
        if not t: continue
        i = r.find(qn("w:rPr") + "/" + qn("w:i")); it = i is not None and i.get(qn("w:val")) not in ("0", "false")
        if out and out[-1][1] == it: out[-1][0] += t
        else: out.append([t, it])
    s = ""
    for t, it in out:
        if it and t.strip():
            a, b, c = re.match(r"(\s*)(.*?)(\s*)$", t, re.S).groups(); s += f"{a}*{b}*{c}"
        else: s += t
    return s.replace("\u200b", "")

def caratula(D):
    body = D.d.element.body; kids = list(body)
    for e in kids[13:]:
        if e.tag != qn("w:sectPr"): body.remove(e)
    t = body.find(qn("w:tbl")); R = {plain(r.findall(qn("w:tc"))[0]).strip(): r for r in t.findall(qn("w:tr"))}
    def put(c, s):
        ts = list(c.iter(qn("w:t"))); ts[0].text = s; ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for x in ts[1:]: x.text = ""
    def fill(r, a, b): c = r.findall(qn("w:tc")); put(c[0], a); put(c[1], b); return r
    nom = R["Nombres y Apellidos"]; nom.addnext(fill(copy.deepcopy(nom), "C.I", "5.482.092-1"))
    fill(R["Anteproyecto"], "Trabajo Final", "Grado")
    R["Anteproyecto"].addnext(fill(copy.deepcopy(nom), "Correo electrónico", "pablo.pereira.p@estudiantes.utec.edu.uy"))
    fill(R["Docente/s tutor/es"], "Docente/s tutor/es", "Nahuel Deniz, Lucas Baldezzari")
    tit = next(p for p in D.d.paragraphs if p.text.startswith("CONTROL DEL TREN SUPERIOR"))
    tit.runs[0].text = "COSECHA DE MANZANAS CON UN ROBOT HUMANOIDE DE MANOS HÁBILES Y SENSORIZADAS MEDIANTE CONTROL HÍBRIDO BASADO EN APRENDIZAJE POR REFUERZO PROFUNDO"
    for x in tit.runs[1:]: x.text = ""
    D.note(tit.runs[:1], "Título cambiado el 30/12/2026 por decisión de Pablo; falta confirmarlo con los tutores. Título del anteproyecto: «Control del tren superior de un robot humanoide con manos hábiles y sensorizadas para la cosecha de manzanas mediante aprendizaje por refuerzo profundo».")
    fill(R["Fecha de Entrega"], "Fecha de presentación", "18/01/2027"); t.remove(R["Código Anteproyecto"])

def tramo(D, a, b):
    k = [e for e in D.src if e.tag == qn("w:p")]; T = [plain(e).replace("\u200b", "").strip() for e in k]
    i = max(j for j, x in enumerate(T) if x == a); j = next(j for j in range(i + 1, len(T)) if T[j] == b); return k[i + 1:j]

ABREV = """CRBA|CoM"""
def preliminares(D, entries):
    D.section(fmt="lowerRoman", start=2, reuse=True, romano=("ii",))
    def pre(t, brk=False, rom=None, start=None):  # rom: sección propia con el número romano escrito
        if rom: D.section(fmt="lowerRoman", start=start, romano=rom)
        D.head(t, 1, style="Tesis Preliminar"); D.d.paragraphs[-1].paragraph_format.page_break_before = brk
    pre("DECLARACIÓN DE AUTORÍA", False)
    D.P("Yo, Pablo Kevin Pereira Pérez con documento de identidad 5.482.092-1, estudiante de Ingeniería en Mecatrónica de UTEC ITR Suroeste Fray Bentos, en relación a la Tesis Final titulada “COSECHA DE MANZANAS CON UN ROBOT HUMANOIDE DE MANOS HÁBILES Y SENSORIZADAS MEDIANTE CONTROL HÍBRIDO BASADO EN APRENDIZAJE POR REFUERZO PROFUNDO” código PIM26002, para su defensa y evaluación, declaro la autoría y originalidad del mismo, así mismo, que todas las fuentes de información que han sido citadas o utilizadas como argumento de este trabajo están referenciadas en él y fueron incluidas en las Referencias Bibliográficas.")
    D.P("Fray Bentos, enero, del 2027")
    D.P("__________________________").paragraph_format.space_before = Cm(2)
    D.P("Pablo Kevin Pereira Pérez")
    D.section(fmt="lowerRoman", first_blank=True)  # manual 3.1.3: el acta no se numera ni se cuenta
    pre("ACTA DE EVALUACIÓN", False); D.P("[COMPLETAR: insertar el acta del Anexo C del manual. No se considera en la numeración.]")
    pre("AGRADECIMIENTOS", rom=("iii",), start=3); D.P("[COMPLETAR: los redacta Pablo.]")
    import cap5; pre("RESUMEN", rom=("iv",), start=4); D.P(cap5.RESUMEN)
    D.P("**Palabras clave:** cosecha robótica; robot humanoide; aprendizaje por refuerzo profundo; mano robótica; simulación.")
    pre("ABSTRACT", rom=("v",), start=5); D.P(cap5.ABSTRACT); D.P("**Keywords:** robotic harvesting; humanoid robot; deep reinforcement learning; robotic hand; simulation.")
    pre("ÍNDICE", rom=("vi", "vii"), start=6); D.index("H", entries)
    pre("ÍNDICE DE TABLAS", rom=("viii",), start=8); D.index("T", entries)
    pre("ÍNDICE DE FIGURAS", rom=("ix",), start=9); D.index("F", entries)
    pre("GLOSARIO DE ABREVIATURAS", rom=("x",), start=10)
    for a, b in (("DRL", "Aprendizaje por refuerzo profundo (*Deep Reinforcement Learning*)"), ("ELU", "Unidad lineal exponencial (*Exponential Linear Unit*)"), ("FAO", "Organización de las Naciones Unidas para la Alimentación y la Agricultura"),
        ("GAE", "Estimación generalizada de la ventaja (*Generalized Advantage Estimation*)"), ("GPU", "Unidad de procesamiento gráfico (*Graphics Processing Unit*)"), ("IA", "Inteligencia artificial"), ("IK", "Cinemática inversa (*Inverse Kinematics*)"), ("IVA", "Impuesto al Valor Agregado"), ("KL", "Divergencia de Kullback-Leibler"), ("LLM", "Modelo de lenguaje de gran escala (*Large Language Model*)"),
        ("MDP", "Proceso de decisión de Markov (*Markov Decision Process*)"), ("NFU", "*National Farmers' Union*"), ("NIST", "*National Institute of Standards and Technology*"), ("ODS", "Objetivos de Desarrollo Sostenible"), ("PD", "Control proporcional-derivativo"),
        ("PPO", "*Proximal Policy Optimization*"), ("ROS 2", "*Robot Operating System 2*"), ("SAC", "*Soft Actor-Critic*"), ("SysML", "Lenguaje de modelado de sistemas (*Systems Modeling Language*)"), ("TD3", "*Twin Delayed Deep Deterministic Policy Gradient*"), ("USD", "Dólares estadounidenses"), ("UTE", "Administración Nacional de Usinas y Trasmisiones Eléctricas"), ("UTEC", "Universidad Tecnológica del Uruguay")):
        D.P(f"**{a}:** {b}.", style="Tesis Primero")

def capitulo1(D):
    D.chapter(1, "CAPÍTULO 1. EL PROBLEMA", start=1)
    D.H(2, "PLANTEAMIENTO DEL PROBLEMA"); usados = set()
    for p in tramo(D, "PLANTEAMIENTO DEL PROBLEMA", "OBJETIVOS"):
        t = markup(p).strip()
        if not t: continue
        if t.startswith("Desde el punto de vista ingenieril"): D.P(VIABLE, c="Párrafo nuevo (30/12/2026): hace explícitos la factibilidad, la vulnerabilidad y el valor teórico que pide el ítem B.1.3 de la rúbrica. No agrega datos que no estén en el resto de la tesis.")
        c = None
        for i, (a, b, mot) in enumerate(CAMBIOS):
            if a in t: t = t.replace(a, b); usados.add(i); c = (c + "\n\n" if c else "") + f"Cambio en este párrafo. Antes: «{a}». Motivo: {mot}"
        D.P(t, c=c, style="Tesis Cita" if t.startswith("La tecnología puede curar") else None)
    assert len(usados) == len(CAMBIOS), usados
    obj = [markup(p).strip() for p in tramo(D, "OBJETIVOS", "ANTECEDENTES")]; obj = [x for x in obj if x]
    for a, b in OBJ:
        assert sum(a in x for x in obj) == 1; obj = [x.replace(a, b) for x in obj]
    D.H(2, "OBJETIVOS"); D.H(3, "Objetivo General"); D.P(obj[1])
    D.H(3, "Objetivos Específicos"); i4, i5 = (next(i for i, x in enumerate(obj[3:]) if w in x) for w in ("por ejemplo", "al menos algunos"))
    D.L(obj[3:], num=True, c={i4: "Sugerencia, sin aplicar: quitar «por ejemplo» y «etc.» y dejar la lista cerrada. Un objetivo abierto no permite verificar si se cumplió. Conviene consultarlo con los tutores.",
        i5: "Sugerencia, sin aplicar: cambiar «al menos algunos escenarios de prueba» por «escenarios de prueba». Conviene consultarlo con los tutores."})
    D.P("Los objetivos conservan la formulación del anteproyecto. El título, en cambio, se ajustó para reflejar que el sistema final es híbrido. Durante el desarrollo, el alcance se precisó en dos aspectos. El aprendizaje por refuerzo quedó concentrado en la aproximación de un solo brazo, el derecho, y las demás fases se resolvieron con rutinas programadas. El quinto objetivo, a su vez, extiende al robot real lo que el objetivo general plantea en simulación. La {S:alcance} detalla ambas cuestiones.",
        c="En los objetivos solo se quitaron dos comas (general y quinto). Las demás sugerencias están en comentarios sobre los objetivos 4 y 5.")
    D.H(2, "ALCANCE Y LIMITACIONES", "alcance")
    D.P("Cosechar una manzana con un robot humanoide involucra percepción, equilibrio, movimiento del brazo, contacto y transporte. Este trabajo no desarrolla todos esos componentes desde cero. En esta sección se delimita qué se construyó, qué se tomó de terceros y qué no permiten afirmar los resultados.")
    D.H(3, "Alcance")
    D.P("La tarea estudiada es la cosecha de una manzana por vez con el brazo y la mano derechos del Unitree G1. Comienza con la fruta colgada del árbol y termina cuando esta queda depositada en una canasta. Los tres movimientos centrales son la aproximación, el agarre y el desprendimiento, y el sistema final los resuelve de manera híbrida ({F:act}). Los diagramas de esta tesis siguen, de forma simplificada, la notación SysML (Object Management Group [OMG], 2024). Por ese motivo se lo denomina *sistema híbrido*:",
        c="El anteproyecto preveía un agente por fase. El sistema vigente usa RL solo en la aproximación y al ubicar la palma sobre la canasta. Configuración: logs/v7_work/frozen_h5.")
    D.L(["La **aproximación** la ejecuta una política entrenada mediante aprendizaje por refuerzo profundo, que comanda las siete articulaciones del brazo. La orientación de la cintura y la dirección de llegada se eligen antes del movimiento, a partir de un mapa construido con ejecuciones de esa misma política. Mientras el brazo avanza, la posición recordada de la fruta se corrige con el desplazamiento que el robot estima de su propio cuerpo.",
         "El **agarre** y el **desprendimiento** se resuelven con rutinas programadas. El cierre de los dedos se regula con dos señales de contacto: la presión medida por la mano y el atraso de cada articulación respecto de su posición deseada. También se entrenaron agentes para el agarre, pero no superaron a la rutina programada, por lo que no integran el sistema final.",
         "El **equilibrio y la marcha** quedan a cargo de un controlador de Unitree, que no se modificó."],
        c="Agentes de agarre frente al cierre programado: docs/system_overview (SYSTEM_OVERVIEW 2026-12-12, fila «Grasp v2 / v3»): 52/80 y 52/80 frente a 49/80, sin ganancia clara. El detalle irá en el capítulo 4 y en el anexo.")
    D.P("El sistema coordina la cintura, el brazo y la mano, pero la cosecha se realiza solo con el brazo y la mano derechos. Esta decisión simplificó el desarrollo, ya que probar cada modificación con ambos brazos habría duplicado los casos por evaluar. Se buscó primero un sistema confiable con un brazo, para a futuro trasladarlo al otro. En esta tesis no se desarrolló ni se ensayó la cosecha con el brazo izquierdo. Como ambos brazos son simétricos, se espera que el procedimiento sea similar, aunque no se comprobó. Elegir qué brazo usar para cada fruta y hacia dónde girar la cintura en ese caso es un problema distinto, que queda fuera del alcance.",
        c="Párrafo nuevo (30/12/2026), a pedido de Pablo: por qué se trabajó con un solo brazo.")
    D.P("La cámara actual también limita el provecho de un segundo brazo. Su campo visual es reducido ({S:evovision}), de modo que en cada imagen aparecen pocas manzanas y muy cercanas entre sí. Ambos brazos trabajarían entonces sobre casi las mismas frutas. Con más cámaras, por ejemplo una en cada muñeca, la zona observable sería mayor y se aprovecharía mejor el alcance de los dos.",
        c="Observación de Pablo (30/12/2026). El campo visual reducido está medido (O1: 16 % del volumen de entrenamiento visible con la cintura al frente). La cantidad de manzanas por imagen y el beneficio de más cámaras no se midieron.")
    D.P("La evaluación cuantitativa se realizó en simulación, sobre árboles generados con geometría, rigidez y frutos variables. El resultado principal se obtuvo en un motor de física distinto del utilizado para entrenar, y se comparó con el del simulador de entrenamiento para comprobar que el desempeño no dependiera de uno solo.")
    D.P("La evaluación respeta una regla: ninguna decisión del sistema puede apoyarse en un dato que el robot real no tendría. El simulador conoce la posición exacta de cada fruta y el instante en que se corta el pedúnculo, pero esa información se reserva para entrenar y para calificar el resultado. Una revisión del programa mostró que las versiones anteriores no la cumplían por completo. La corrección se describe en la {S:evoinfo}.")
    D.FIG("act", FIG + "act_cosecha.png", 15.2, "Diagrama de actividad de la cosecha en el sistema final. Azul: política aprendida por refuerzo; amarillo: red entrenada de forma supervisada; naranja: rutinas programadas; verde: percepción visual; violeta: controlador de terceros. Notación SysML. Elaboración propia.")
    D.H(3, "Validación Física dentro de un Diseño Iterativo", "iterativo")
    D.P("Las pruebas en el robot real se realizaron en octubre de 2026, en el laboratorio de Harper Adams University. En ellas se utilizó un árbol artificial, con manzanas también artificiales sujetas mediante imanes. El robot logró desprender y retirar manzanas de esa maqueta, lo que mostró que una política entrenada en simulación podía operar en el equipo físico.",
        c="Los conteos por corrida irán en el capítulo 4, desde los registros originales (logs/sim2real/toy_reach_single).")
    D.P("Estas pruebas cumplieron una función de diagnóstico dentro de un proceso iterativo. Entre una corrida y otra se modificaban el programa, los parámetros o la posición del equipo, con el fin de corregir lo observado. Los registros y las notas de esas sesiones orientaron luego los cambios en el simulador y en el sistema de control que condujeron a la versión final ({F:iter}).")
    D.P("De ese procedimiento se derivan dos consecuencias. En primer lugar, los intentos físicos no constituyen una muestra homogénea, por lo que no se estima con ellos una tasa de éxito general. En segundo lugar, la versión final del sistema se evaluó solo en simulación: las mejoras posteriores a octubre no volvieron a probarse en el robot.")
    D.FIG("iter", FIG + "act_iterativo.png", 15.2, "Diagrama de actividad del desarrollo iterativo. Azul: simulación; naranja: robot real; verde: análisis de registros; gris con borde discontinuo: etapa no realizada. Notación SysML. Elaboración propia.")
    D.H(3, "Limitaciones", "limitaciones")
    D.P("Los resultados deben interpretarse bajo las siguientes limitaciones:")
    D.L(["**No se trabajó con árboles ni manzanas reales.** La maqueta reproduce la geometría de la tarea, pero sus imanes no se comportan como la zona de abscisión. Las manzanas eran piezas decorativas, mucho más livianas que una fruta, por lo que las pruebas físicas no verifican la capacidad de sostener su peso. Tampoco reproducen la textura de la piel ni la variabilidad de un cultivo.",
         "**El daño a la fruta no se midió.** Las manzanas artificiales no se magullan y en simulación se modelaron como cuerpos rígidos. La fuerza de contacto simulada se registró como indicador, sin validación experimental. Los valores obtenidos superan los umbrales publicados en buena parte de los casos, por lo que no puede descartarse el daño. Solo un ensayo con fruta real permitiría determinarlo.",
         "**La manzana no se observa durante toda la aproximación.** El brazo la oculta a la cámara de la cabeza, única fuente visual del sistema. Su posición se mide antes de avanzar. Después se corrige el movimiento del propio robot, pero no el de la fruta si el viento o un roce la desplazan.",
         "**El desempeño depende del modelo de contacto.** Los simuladores representan de manera distinta la fricción entre los dedos y el fruto, y no se dispone de una medición física que indique cuál se acerca más a la realidad.",
         "**El desprendimiento se modeló con datos de otra variedad.** La resistencia del pedúnculo sigue las mediciones de Li et al. (2016) sobre manzanas Gala, en ramas cortadas. Otra variedad o grado de madurez puede exigir una fuerza distinta. Tampoco se ensayó el sistema contra un pedúnculo real.",
         "**Parte de la percepción se supone.** La cámara simulada entrega una posición y un tamaño con error, pero no se simuló el reconocimiento de la fruta en la imagen. La canasta ocupa un lugar conocido al comenzar.",
         "**Los escenarios son acotados.** No se consideraron el follaje denso, el viento, la lluvia ni la operación prolongada en un huerto."],
        c="Daño: Pablo propone como argumento las ganancias internas de los dedos. Se deja como hipótesis porque en la simulación vigente la fuerza máxima de un eslabón sobre la fruta superó 24,33 N en 189 de 400 árboles y 11,23 N en 379 (columna apple_force_max_N de bench/doc_hyb_bal.csv). Puede deberse al modelo rígido, pero no permite concluir ausencia de daño.\n\nFollaje, viento y lluvia: confirmar que ninguna escena final los incluye como factor evaluado.")

def capitulo2(D):
    D.chapter(2, "CAPÍTULO 2. MARCO TEÓRICO")
    D.P("Para cosechar una manzana, la mano debe llegar al fruto sin empujarlo, sujetarlo con fuerza suficiente para vencer la resistencia del pedúnculo y retirarlo sin que se deslice. Cada una de esas exigencias remite a un campo distinto: el control de movimiento, la mecánica del contacto y la biomecánica de la planta. La {F:bdd} relaciona las fases de la cosecha con esos fundamentos.")
    D.FIG("bdd", FIG + "bdd_fundamentos.png", 14, "Diagrama de bloques de las fases de la cosecha y los fundamentos teóricos que requieren. El rombo indica composición y la flecha discontinua, dependencia. Notación SysML. Elaboración propia.")
    D.P("Este capítulo reúne los conocimientos necesarios para abordarlas. La {S:antecedentes} examina trabajos previos y los contrasta con esta tesis. La {S:bases} presenta los fundamentos que se utilizan en los capítulos siguientes, desde el desprendimiento del fruto hasta la transferencia de políticas al robot. La {S:terminos} fija el significado de los términos básicos y la {S:variables} define las variables del estudio.")
    D.H(2, "ANTECEDENTES", "antecedentes")
    D.P("Los antecedentes se ordenan según la pregunta que ayudan a responder: qué logra hoy un robot cosechador, cómo se sujeta y se separa una fruta, y cómo se entrena en simulación una política que luego debe funcionar en un robot.")
    D.H(3, "Sistemas de Cosecha Robótica")
    D.P("Birrell et al. (2020) desarrollaron Vegebot, un robot para cosechar lechuga iceberg, un cultivo que se daña con facilidad. El sistema combina dos redes neuronales, que localizan y clasifican las plantas, con un efector final diseñado a medida y un control que detecta el suelo por realimentación de fuerza ({F:vegebot}). En las pruebas de campo separó 31 de las 32 lechugas intentadas. El éxito de cosecha fue del 88 %, con un ciclo medio de 31,7 s y una tasa de daño del 38 %.",
        c="Cifras verificadas en el artículo (tabla de resultados de campo): 32 intentadas, 31 separadas, 88 %, 31,7 s, 38 %.")
    D.FIG("vegebot", FIG + "veg-000.png", 13.5, "Procesos de entrenamiento y funcionamiento de Vegebot. Los procesos clave se muestran en verde. Reproducido de Birrell et al. (2020, Fig. 4). CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).")
    D.P("De este trabajo interesan dos aspectos. El primero es metodológico: los autores informaron por separado el éxito, el tiempo de ciclo y el daño, y mostraron que un sistema puede separar casi todos los productos y aun así dañar una parte importante. El segundo es el costo de la especialización, ya que un efector diseñado para la lechuga no se traslada a otro cultivo sin un rediseño. Esta tesis adopta la posición opuesta, con un robot y una mano de propósito general, y asume a cambio un control más complejo.")
    D.P("Munn (2026) abordó otra dificultad: un huerto real solo está disponible unas semanas al año y no permite repetir un ensayo. Su propuesta, OrchardBench, es un banco de pruebas de manzanos simulados con ramas flexibles, frutos que se desprenden bajo carga y follaje móvil. El controlador analítico de referencia tuvo éxito en cerca del 40 % de los frutos detectados. Esta tesis comparte la idea de evaluar sobre árboles aleatorizados y reproducibles, aunque con un árbol más simple. Las tasas no son comparables de forma directa, porque difieren el robot, la percepción y la dificultad de la escena.",
        c="Referencia nueva, posterior al anteproyecto. arXiv:2607.06337, leída. Es una prepublicación, sin revisión por pares.")
    D.H(3, "Sujeción y Desprendimiento de la Fruta")
    D.P("Li et al. (2026) diseñaron un efector subactuado de tres dedos, con acoplamiento rígido-flexible, para cosechar manzanas sin dañarlas. Mediante ensayos de compresión sobre manzanas Red Fuji determinaron una fuerza mínima de daño de 24,33 N. A partir de ese dato limitaron a 24 N la fuerza de los dedos distales. El efector envolvió el fruto en 1,30 s de media, con un error porcentual absoluto medio del 5,98 % entre la fuerza simulada y la medida. La {F:ensayos} muestra las curvas de fuerza de esos ensayos.",
        c="Verificado en el artículo. El umbral de 24,33 N corresponde a la región superior del fruto.")
    D.FIG("ensayos", "image10.png", 14.5, "Ensayos de laboratorio de un efector de tres dedos: (a-c) fuerza de contacto entre las falanges proximal (PPRS), media (MPRS) y distal (DPRS) de un dedo y manzanas pequeñas, medianas y grandes; (d-f) posturas envolventes al completar el agarre. Adaptado de Li et al. (2026, Fig. 14). CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).")
    D.P("Este antecedente aporta el umbral de daño de referencia que se utiliza en la {S:dano}. También es la configuración más cercana a la mano Dex3-1, que tiene tres dedos. La diferencia es relevante: aquel efector se construyó para distribuir la fuerza sobre la manzana, mientras que la Dex3-1 es una mano de uso general con superficies más rígidas.",
        c="«Superficies más rígidas»: afirmación cualitativa. Confirmar con la hoja de datos de la Dex3-1 o quitarla.")
    D.P("Zhuang et al. (2023) estudiaron el mismo problema desde el control. Representaron la fruta con el modelo viscoelástico de Burgers y diseñaron un control de impedancia cuyos parámetros se ajustan durante la sujeción ({F:impedancia}). Su trabajo indica que la rigidez aparente del fruto cambia a lo largo del agarre, por lo que una ley de parámetros fijos no responde igual en todas sus etapas.")
    D.FIG("impedancia", "image9.png", 11.5, "Estructura del sistema de control de impedancia basado en fuerza. Adaptado de Zhuang et al. (2023, Fig. 6). CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).")
    D.P("Zhao et al. (2024) se ocuparon de lo que ocurre cuando la fuerza no alcanza. Entrenaron clasificadores para reconocer tres estados (sin contacto, agarre estable y deslizamiento) en una mano de cinco dedos con sensores triaxiales. Con 130.000 registros, su mejor modelo alcanzó una exactitud del 99,6 % en los tipos de agarre conocidos y superior al 72,0 % en los no vistos, con 4,14 ms por predicción ({F:deslizamiento}). El descenso entre ambos valores muestra que un detector táctil aprendido depende de los agarres con que se entrenó. En esta tesis no se implementó un clasificador de este tipo: el tacto se utiliza para detectar el contacto y regular el cierre de los dedos.",
        c="Cambio respecto del anteproyecto, que anunciaba un «módulo de detección de deslizamiento». No forma parte del sistema final. Las observaciones de deslizamiento sí se usaron en los agentes de agarre entrenados. Confirmar.\n\nLa figura original (© IEEE) se reemplazó por un esquema propio el 30/12/2026.")
    D.FIG("deslizamiento", FIG + "act_deslizamiento.png", 12, "Reconocimiento del estado del agarre a partir de sensores de fuerza. Notación SysML. Elaboración propia, a partir de Zhao et al. (2024).")
    D.P("Jain et al. (2026) aplicaron el aprendizaje por refuerzo a la fase de desprendimiento, con la manzana ya sujeta. Identificaron los parámetros de un simulador a partir de una maqueta de rama y entrenaron la política con PPO. Al transferirla sin ajustes a esa maqueta, desprendió la fruta en el 71 % de los ensayos sin romper la unión de la rama. La política entrenada con una aleatorización más amplia obtuvo un 70 %, una diferencia que los autores consideran estadísticamente indistinguible.",
        c="Referencia nueva, arXiv:2612.03552 (2/12/2026), leída. Es el antecedente más cercano: PPO, manzana, simulación a maqueta. Prepublicación, sin revisión por pares.")
    D.P("Ese trabajo es el más cercano a esta tesis y, a la vez, su complemento. Los autores partieron de un agarre ya resuelto y aprendieron a desprender. Aquí se aprendió a llegar al fruto y el desprendimiento se programó. Ambos utilizaron una maqueta para la validación física, y Jain et al. (2026) advierten que sus uniones magnéticas no se debilitan al flexionarse como lo hace la zona de abscisión. Esa advertencia se aplica también a la maqueta empleada en esta tesis, cuyas manzanas colgaban de imanes.")
    D.H(3, "Políticas Entrenadas en Simulación y Transferidas al Robot")
    D.P("Andrychowicz et al. (2020) entrenaron en simulación una política para reorientar un objeto con una mano Shadow de 24 grados de libertad. Utilizaron PPO y aleatorizaron tanto las propiedades físicas como la apariencia de las imágenes. La política se transfirió a la mano real sin entrenamiento adicional ({F:dactyl}). El resultado mostró que una manipulación con contactos complejos puede aprenderse sin derivar a mano un modelo de esos contactos. Los autores prescindieron de los sensores táctiles porque su ruido era difícil de simular, una dificultad que esta tesis también enfrenta.",
        c="Verificado: el artículo explica que no entregó a la política las lecturas táctiles por su ruido dependiente del estado, difícil de modelar.")
    D.FIG("dactyl", "image8.png", 9.5, "Arquitectura del sistema Dactyl para manipulación diestra con transferencia de simulación a realidad. Reproducido de Andrychowicz et al. (2020, Fig. 2). CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).")
    D.P("Xu et al. (2025) trabajaron sobre el mismo robot Unitree G1 y examinaron cómo ponderar los términos de la recompensa. Propusieron dos capas: una evalúa la tarea principal y la otra ajusta en línea los pesos de los objetivos secundarios ({F:capas}). En simulación, la precisión de seguimiento mejoró un 7,58 % en el tren superior y un 10,30 % en el inferior respecto de una recompensa estática. En esta tesis se optó por pesos fijos dentro de cada entrenamiento, que se revisaron entre una versión y la siguiente. La alternativa es más simple de interpretar, pero traslada el ajuste al diseñador.",
        c="Cambio respecto del anteproyecto, que proponía una ponderación jerárquica y adaptativa. En AppleArmPose v1-v6.5 los términos de currículo solo registran métricas (envs/apple_arm_pose_env_cfg.py). Confirmar que v5 no agrega rampas de pesos.")
    D.FIG("capas", "image4.png", 12.5, "Marco de aprendizaje por refuerzo con recompensas de dos niveles. Adaptado de Xu et al. (2025, Fig. 3). CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).")
    D.P("He et al. (2025), también sobre el G1, propusieron ASAP para reducir la diferencia entre el simulador y el robot. Primero entrenaron una política en simulación. Luego registraron su ejecución real y ajustaron una red que corrige las acciones para que el simulador reproduzca lo observado. Por último, reentrenaron la política en ese simulador corregido ({F:asap}).")
    D.FIG("asap", FIG + "act_asap.png", 15.2, "Etapas del método ASAP. Notación SysML. Elaboración propia, a partir de He et al. (2025).")
    D.P("El recorrido de esta tesis tiene la misma forma general: simulación, prueba física, corrección del simulador y nuevo entrenamiento. La diferencia está en el tercer paso. En ASAP la corrección la aprende una red a partir de trayectorias reales. Aquí la realizó el diseñador, que interpretó registros y notas de las pruebas para modificar el árbol, los límites articulares y las condiciones de entrenamiento. Además, el ciclo quedó abierto, porque no se efectuó una segunda validación física.")
    D.H(3, "Contraste de los Antecedentes")
    D.P("La {T:contraste} resume los trabajos anteriores. Ninguno reúne las cuatro condiciones de esta tesis: un humanoide, una mano de propósito general, una política aprendida y la cosecha completa hasta el depósito.")
    D.TAB("contraste", "Contraste de los antecedentes con la presente tesis.", [
        ["Trabajo", "Plataforma y tarea", "Método", "Validación", "Relación con esta tesis"],
        ["Birrell et al. (2020)", "Robot dedicado; lechuga", "Visión y control con realimentación de fuerza", "Campo", "Toma la separación entre éxito, tiempo y daño. Cambia el robot dedicado por uno general"],
        ["Munn (2026)", "Manipulador móvil; manzana", "Banco de pruebas con controlador analítico", "Simulación", "Comparte la evaluación en árboles aleatorizados. Agrega una política aprendida"],
        ["Li et al. (2026)", "Efector de tres dedos; manzana", "Diseño mecánico y límite de fuerza", "Laboratorio", "Toma el umbral de daño. Cambia el efector dedicado por una mano general"],
        ["Zhuang et al. (2023)", "Robot cosechador; fruta", "Impedancia con ajuste de parámetros", "Simulación y ensayo", "Toma el papel de la rigidez en la fuerza de contacto"],
        ["Zhao et al. (2024)", "Mano de cinco dedos; objetos", "Clasificación del deslizamiento", "Laboratorio", "Comparte el uso del tacto. Lo limita a la detección de contacto"],
        ["Jain et al. (2026)", "Brazo fijo; desprendimiento", "PPO con identificación del simulador", "Maqueta", "Aprende el desprendimiento. Esta tesis aprende la aproximación"],
        ["Andrychowicz et al. (2020)", "Mano fija; reorientación", "PPO con aleatorización", "Mano real", "Toma la aleatorización de dominio"],
        ["Xu et al. (2025)", "Unitree G1; movimiento", "Recompensa de dos capas", "Simulación", "Comparte el robot. Conserva pesos fijos"],
        ["He et al. (2025)", "Unitree G1; movimiento", "Corrección aprendida del simulador", "Robot real", "Comparte el ciclo iterativo. La corrección es manual"],
      ], [2.6, 3.0, 3.2, 2.1, 4.6], "Nota. Elaboración propia.")
    D.P("Del contraste surgen dos tensiones que recorren el resto del documento. La primera opone un efector especializado, que simplifica el agarre, a una mano general, que obliga a resolverlo por control. La segunda se refiere a qué conviene aprender. Andrychowicz et al. (2020) aprendieron el contacto completo, Jain et al. (2026) solo el desprendimiento, y Li et al. (2026) no aprendieron ninguna fase. En esta tesis la decisión se tomó por comparación experimental de cada fase.")

    D.H(2, "BASES TEÓRICAS", "bases")
    D.H(3, "Mecánica del Desprendimiento", "desprend")
    D.P("Quien cosecha una manzana a mano rara vez tira de ella en línea recta: la inclina y la gira hasta que se suelta. La razón está en la unión con la planta. El fruto cuelga de un *pedúnculo*, que se une a la rama en la *zona de abscisión*, una región más débil que los tejidos vecinos. Allí se produce la separación cuando el esfuerzo es suficiente.")
    D.P("La dirección del esfuerzo modifica la fuerza requerida. Li et al. (2016) midieron esa relación con manzanas Gala en ramas cortadas. Flexionaron el pedúnculo 10°, 20° y 30° respecto de su dirección natural de crecimiento y luego tiraron hasta separarlo. Ajustaron una curva para la flexión a favor de esa dirección y otra para la flexión en contra. El promedio de ambas, que Jain et al. (2026) emplearon en su simulador, es",
        c="Leído en el artículo original (PDF que aportó Pablo): Ec. 3, en contra, 0,02θ²−1,32θ+26,03 (R² = 0,79); Ec. 4, a favor, 0,01θ²−0,99θ+26,15 (R² = 0,78). La ecuación del texto es el promedio, como en Jain et al. (2026, Ec. 1).")
    D.EQ("desprend", r"F_d(\theta_b)=s\,(0{,}015\,\theta_b^{2}-1{,}155\,\theta_b+26{,}09),")
    D.P("donde $F_d$ es la fuerza de desprendimiento, en newtons, $\\theta_b$ es el ángulo de flexión del pedúnculo, en grados, y $s$ es un factor adimensional que representa la variación entre frutos. Con $s=1$, una tracción sin flexión requiere 26,1 N, mientras que con una flexión de 30° bastan 4,9 N. El ajuste vale entre 10° y 30°: el valor sin flexión es una extrapolación, porque esa fuerza excedía el rango del sensor utilizado.")
    D.P("El mismo trabajo mostró que la flexión sola también separa la fruta. Sin tirar de ella, el pedúnculo cedió con ángulos de 30,5° a 70,9°. Existen, por lo tanto, dos caminos: tirar con mucha fuerza en línea recta o inclinar la fruta y tirar con poca. El segundo es el que aplica una persona y el que se adoptó en esta tesis ({S:evodespr}).",
        c="Li et al. (2016), Fig. 7: ensayo de péndulo, 50 frutos.")
    D.P("Los valores publicados varían. Munn (2026) adoptó un intervalo de 14 a 23 N para simular la separación y señaló que la bibliografía informa entre 9 y 40 N. Por esa dispersión, en un simulador conviene tratar la resistencia del pedúnculo como un intervalo y no como una constante. La consecuencia para el control es directa: antes de tirar, la mano debe flexionar el fruto.")
    D.H(3, "Daño Mecánico de la Manzana", "dano")
    D.P("La fuerza de los dedos tiene un límite superior. La pulpa de la manzana es *viscoelástica*, es decir, su deformación depende de la fuerza y también del tiempo durante el cual se aplica. Superado cierto nivel, las células se rompen y aparece una magulladura, a veces horas después. Por ese motivo, que una fruta no se parta ni muestre marcas inmediatas no garantiza que esté intacta.")
    D.P("La {T:umbral} reúne los valores publicados por dos trabajos, que difieren entre sí. Li et al. (2026) comprimieron manzanas Red Fuji hasta provocar la lesión. Li et al. (2016) sujetaron manzanas Pink Lady con dedos de un robot y encontraron que la superficie podía magullarse a partir de una fuerza de agarre de 11,23 N, equivalente a una presión de 0,29 MPa.",
        c="Li et al. (2016): «the contact points on the surface of Pink Lady apple could be bruised when the grasping force surpasses 11.23 N or grasping pressure surpasses 0.29 MPa». Tabla 2: 11,23 ± 1,13 N. Es la fuerza media por punto de contacto en el patrón de menor fuerza, no un ensayo de umbral.")
    D.TAB("umbral", "Fuerzas asociadas al daño de la manzana según la bibliografía.", [
        ["Variedad y condición", "Magnitud", "Valor (N)", "Fuente"], ["Pink Lady, sujeta por dedos robóticos", "Fuerza de agarre con posible magulladura", "11,23", "Li et al. (2016)"],
        ["Red Fuji, región superior", "Fuerza mínima de daño", "24,33", "Li et al. (2026)"], ["Red Fuji, región media", "Fuerza mínima de daño", "26,38", "Li et al. (2026)"],
        ["Red Fuji, región inferior", "Fuerza mínima de daño", "26,37", "Li et al. (2026)"], ["Efector con control activo", "Límite de fuerza aplicado", "24", "Li et al. (2026)"]], [5.2, 4.9, 2.2, 3.2], "Nota. Elaboración propia con datos de las fuentes indicadas.")
    D.P("La diferencia entre 11,23 y 24,33 N indica que no existe un umbral único. Cambian la variedad, la forma del dedo y el área de contacto. La misma fuerza, repartida en una superficie mayor, produce menos presión y puede resultar inofensiva. En consecuencia, comparar una fuerza simulada con estos valores ofrece un indicio de riesgo, no una medida de daño. En esta tesis se informan ambos.",
        c="Se retiró el rango de 20 a 40 N «para otras frutas»: dependía de Song et al. (2025), que no pude verificar. El simulador sí sortea un umbral entre 20 y 40 N por árbol (envs/mdp/domain_randomization.py): se explicará en el capítulo 3 como decisión de diseño.")
    D.H(3, "Estabilidad del Agarre", "agarre")
    D.P("Entre la fuerza que desprende el fruto y la que lo daña queda un margen en el que debe operar la mano. Para estimarlo se necesita un modelo del contacto. Un dedo que presiona sobre una superficie puede transmitir una fuerza normal y, gracias a la fricción, otra tangencial. Según el modelo de Coulomb, no hay deslizamiento mientras se cumpla")
    D.EQ("coulomb", r"\sqrt{f_x^{2}+f_y^{2}}\le \mu f_n,\qquad f_n\ge 0,")
    D.P("donde $f_n$ es la fuerza normal, $f_x$ y $f_y$ son las componentes tangenciales, todas en newtons, y $\\mu$ es el coeficiente de fricción, adimensional (Lynch y Park, 2017). Las fuerzas que satisfacen la {E:coulomb} forman el *cono de fricción*, cuyo semiángulo es $\\alpha=\\arctan\\mu$ ({F:cono}a). Si la fuerza requerida cae fuera del cono, el dedo desliza.")
    D.FIG("cono", FIG + "cono_friccion.png", 13, "Fricción y agarre: (a) cono de fricción de un contacto, con la fuerza normal $f_n$, la tangencial $f_t$ y el semiángulo $\\alpha$; (b) vista superior esquemática de un agarre de tres dedos, con el cono de cada contacto. Elaboración propia, a partir de Lynch y Park (2017).")
    D.P("Un agarre tiene *clausura de fuerza* cuando los contactos, con fuerzas contenidas en sus conos, pueden equilibrar cualquier fuerza y momento externos sobre el objeto (Lynch y Park, 2017). La alternativa es la *clausura de forma*, en la que la geometría inmoviliza el objeto sin ayuda de la fricción. Esta última exige al menos siete contactos puntuales en el espacio. Una mano que llega al fruto desde un solo lado difícilmente los consigue bien distribuidos, por lo que el agarre de la manzana depende de la fricción ({F:cono}b).",
        c="Verificado en Modern Robotics, Teorema 12.6 (siete contactos) y sección 12.2.3 (clausura de fuerza).")
    D.P("Una estimación sencilla muestra cuánto pesa esa dependencia. Se supone que tres dedos presionan con la misma fuerza normal $N$ y que la tracción $T$ se reparte por igual entre ellos, en dirección tangencial. Se omiten el peso del fruto y los contactos con la palma. La condición de no deslizamiento es entonces")
    D.EQ("minima", r"N\ge \frac{T}{3\mu}.")
    D.P("Para una fricción ilustrativa de $\\mu=0{,}6$ y una tracción sin flexión de 26,1 N, cada dedo debe aplicar al menos 14,5 N. Con el pedúnculo flexionado 30°, el mínimo desciende a 2,7 N. Si la fricción fuera de 0,35, la tracción recta exigiría 24,9 N, un valor superior a los dos umbrales de la {T:umbral}. Aun con $\\mu=0{,}6$, tirar en línea recta supera el menor de ellos. La {F:margen} extiende el cálculo a los ángulos intermedios: flexionar antes de tirar amplía el margen entre soltar la fruta y dañarla.",
        c="Cálculo propio. 26,09/(3·0,6)=14,5; 4,94/(3·0,6)=2,7; 26,09/(3·0,35)=24,9. El valor de μ es ilustrativo, no medido.")
    D.FIG("margen", FIG + "margen_fuerza.png", 12, "Fuerza normal mínima por dedo para no deslizar, según la flexión del pedúnculo y dos coeficientes de fricción ilustrativos. Cálculo propio con las Ecuaciones (2.1) y (2.3), $s=1$, y los umbrales de Li et al. (2016) y Li et al. (2026).")
    D.P("De la {E:minima} se desprende además que la caída de un fruto no revela por sí sola cuánta fuerza se aplicó. Un agarre puede fallar porque la fuerza es baja, porque la fricción es escasa o porque los dedos quedaron mal ubicados. Distinguir esas causas requiere medir la fuerza.")
    D.H(3, "La Mano Dex3-1 y la Percepción Táctil", "mano")
    D.P("La Unitree Dex3-1 tiene tres dedos y siete grados de libertad: tres en el pulgar, dos en el índice y dos en el medio. Incorpora 33 sensores de presión distribuidos en su superficie (Unitree Robotics, s.f.-b). El robot G1 que la sostiene cuenta además con una cámara de profundidad y un lídar (Unitree Robotics, s.f.-a).")
    D.P("La visión y el tacto aportan información distinta. La cámara localiza la manzana a distancia, pero pierde utilidad cuando el brazo y la mano la ocultan, que es justo cuando comienza el contacto. A partir de ese momento, solo el tacto y la posición de los dedos informan lo que ocurre. Yamaguchi y Atkeson (2019) describen dos usos frecuentes de esa información: evaluar si el agarre se logró y aumentar la fuerza cuando se detecta un deslizamiento.")
    D.P("La tecnología del sensor condiciona lo que puede medirse. Los sensores ópticos triaxiales estiman tanto la fuerza normal como la tangencial, lo que permite anticipar el deslizamiento (Yussof et al., 2010). Los basados en visión neuromórfica alcanzan un error cuadrático medio inferior a 0,1 en la estimación de fuerza (Baghaei Naeini, 2020). Los sensores de presión, como los de la Dex3-1, solo responden a la componente normal. Permiten reconocer que hubo contacto y estimar su intensidad, pero no miden de manera directa la fuerza que precede al deslizamiento.",
        c="Baghaei Naeini informa «mean squared error of less than 0.1N»: un error cuadrático medio debería estar en N². Se omite la unidad por esa inconsistencia de la fuente. Este dato era el que el anteproyecto daba sin cita (pendiente 3 de la guía).\n\nYussof et al.: verificado que el sensor es óptico y de tres ejes.")
    D.H(3, "La Cámara y la Oclusión", "camara")
    D.P("Antes de tocar la manzana, el robot debe saber dónde está. Una cámara de profundidad mide la distancia de cada punto de la imagen, pero solo dentro de lo que alcanza a ver. En el modelo *estenopeico*, todos los rayos de luz pasan por un único punto (Szeliski, 2022). Un objeto situado a una distancia $Z$ delante de la cámara y a un costado $X$ aparece en la columna")
    D.EQ("camara", r"u=c_x+f\,\frac{X}{Z},")
    D.P("donde $u$ y $c_x$ se expresan en píxeles, $c_x$ es la columna del centro óptico y $f$ es la distancia focal, también en píxeles. La {E:camara} permite recorrer el camino inverso: si se conocen la columna y la distancia, se obtiene la posición lateral de la fruta. La expresión para las filas es análoga.",
        c="Referencia nueva: Szeliski (2022). El DOI y la edición se comprobaron en Springer; el modelo estenopeico está en el capítulo 2, sobre formación de la imagen. No pude abrir esa sección: verificarla antes de la entrega.")
    D.P("De la misma relación surge el *campo visual*, es decir, el ángulo que abarca una imagen de $W$ píxeles de ancho:")
    D.EQ("campo", r"\alpha=2\,\text{arctan}\left(\frac{W}{2f}\right).")
    D.P("La cámara del robot transmite imágenes de 424 píxeles de ancho, con una distancia focal de 303 píxeles. Su campo horizontal es entonces de unos 70°. Lo que queda fuera de ese ángulo no puede localizarse, aunque el brazo lo alcance.",
        c="2·arctan(424/(2·303,1)) = 69,9°. Parámetros de la imagen transmitida (camera_info), usados también en 3.5.9.2.")
    D.P("El campo visual no garantiza que la fruta se vea. Hay *oclusión* cuando otro cuerpo se interpone entre la cámara y el objeto. Si la cámara está en la cabeza y la mano avanza hacia una manzana ubicada por debajo de ella, el propio brazo puede taparla. El problema se agrava al final del movimiento, cuando más importa la precisión. La {S:evovision} muestra que esta limitación condicionó buena parte del diseño.")
    D.H(3, "Cinemática y Control de las Articulaciones", "control")
    D.P("Para llevar la mano hasta el fruto hay que traducir una posición en el espacio a siete ángulos del brazo. La *cinemática directa* resuelve el sentido sencillo: dado el vector de ángulos $q$, obtiene la pose de la mano, $x=f(q)$. La *cinemática inversa* busca los ángulos que producen una pose deseada. Con siete articulaciones y seis variables de pose suele haber infinitas soluciones, y ninguna si el objetivo está fuera de alcance (Lynch y Park, 2017).")
    D.P("Un método basado en cinemática inversa calcula primero la pose final y luego un camino hacia ella. Ofrece precisión y un comportamiento predecible, pero requiere resolver el problema para cada fruto y puede no encontrar solución. Este es el enfoque de la línea base con la que se compara la política aprendida.")
    D.P("En ambos casos, la salida es una posición deseada para cada articulación. El motor la sigue mediante un control proporcional-derivativo (PD):")
    D.EQ("pd", r"\tau=k_p\,(q_d-q)+k_d\,(\dot{q}_d-\dot{q}),")
    D.P("donde $\\tau$ es el torque, en N·m, $q_d$ y $q$ son los ángulos deseado y medido, en radianes, y $k_p$ y $k_d$ son las ganancias de rigidez y amortiguamiento. Cuando un dedo toca la manzana y se detiene, las velocidades se anulan y queda $\\tau=k_p(q_d-q)$. La {F:ibd} muestra esa cadena. La fuerza de un agarre estático depende entonces de la rigidez y de cuánto se adelanta la posición deseada respecto de la real. El amortiguamiento, en cambio, actúa solo durante el movimiento y suaviza el impacto inicial.",
        c="Relacionado con tu comentario sobre los PID de los dedos: lo que limita la fuerza sostenida es k_p por el adelanto de la consigna (y el torque máximo del motor), no el amortiguamiento. Con los valores reales de k_p de la Dex3-1 y el brazo de palanca se puede acotar la fuerza por dedo en el capítulo 3: sería el mejor respaldo de tu hipótesis.")
    D.FIG("ibd", FIG + "ibd_control.png", 14.5, "Diagrama interno de bloques de la cadena de control de una articulación, desde la posición deseada hasta la fuerza sobre la fruta. Notación SysML. Elaboración propia.")
    D.P("Esta relación permite usar los codificadores de los dedos como un *sensor virtual* de contacto. Mientras el dedo se mueve libre, sigue la posición deseada con un atraso pequeño. Cuando encuentra la manzana, se detiene y el atraso crece, y con él la fuerza que ejerce. Medir ese atraso indica entonces que hay contacto y ofrece una estimación de su intensidad, aun donde la mano carece de sensores de presión. El método tiene límites: la fricción interna del mecanismo introduce error y no se conoce en qué punto del dedo ocurre el contacto.",
        c="Idea aportada por Pablo (28/12/2026) y comprobada en scripts/play_harvest_robot.py: el cierre de cada articulación termina por presión o por atraso del codificador (--wrap_stall 0,25 rad) y el apriete se limita con el mismo atraso (--wrap_max_lag 0,3 rad). Conviene sumar una cita sobre estimación de contacto sin sensor de fuerza.")
    D.P("La {E:pd} describe un resorte y un amortiguador virtuales, la misma idea que generaliza el *control de impedancia*. En él no se impone una fuerza, sino la relación entre el movimiento y la fuerza de contacto (Hogan, 1985). Una articulación poco rígida cede ante el fruto, a costa de una menor precisión. Por eso un control de posición con ganancias moderadas permite sujetar un objeto sin conocer su rigidez, aunque la fuerza resultante no queda regulada de forma explícita.")
    D.H(3, "Aprendizaje por Refuerzo Profundo", "rl")
    D.P("La cinemática inversa indica dónde debe terminar el brazo, pero no cómo evitar que la mano empuje la manzana o roce el tronco en el camino. Escribir reglas para cada situación resulta difícil. El *aprendizaje por refuerzo* ofrece otra vía: un *agente* prueba acciones, recibe una señal numérica que califica sus consecuencias y ajusta su comportamiento para mejorarla (Sutton y Barto, 2018).")
    D.P("El problema se formaliza como un *proceso de decisión de Markov* (MDP), definido por la tupla $\\langle S,A,P,R,\\gamma\\rangle$. Sus elementos son los estados posibles, las acciones, las probabilidades de transición entre estados, la recompensa y el factor de descuento. En cada paso el agente elige una acción $a_t$ y el entorno responde con una nueva observación y una recompensa ({F:mdp}). Un robot no accede al estado completo, sino a una *observación* $o_t$ formada por lo que miden sus sensores.")
    D.FIG("mdp", FIG + "lazo_mdp.png", 12.5, "Interacción entre el agente y el entorno en la tarea de cosecha. Elaboración propia, a partir de Sutton y Barto (2018).")
    D.P("La regla que asigna acciones a observaciones se denomina *política*, $\\pi_\\theta(a_t|o_t)$. En el aprendizaje por refuerzo profundo es una red neuronal de parámetros $\\theta$. Entrenarla consiste en maximizar el retorno esperado:")
    D.EQ("retorno", r"J(\theta)=E_{\pi_\theta}\left[\sum_{t=0}^{H} \gamma^{t}r_t\right],")
    D.P("donde $r_t$ es la recompensa en el paso $t$, $H$ es la duración del episodio y $\\gamma$, entre 0 y 1, reduce el peso de las recompensas lejanas. Con $\\gamma$ cercano a cero el agente solo atiende al efecto inmediato. Con $\\gamma$ cercano a uno acepta un rodeo si este conduce a un mejor resultado, por ejemplo, separar la mano del tronco antes de avanzar hacia la fruta.")
    D.H(4, "Elección del algoritmo")
    D.P("Tres algoritmos son habituales en control continuo. TD3 (Fujimoto et al., 2018) y SAC (Haarnoja et al., 2018) reutilizan experiencias almacenadas, por lo que aprenden con menos interacciones. PPO (Schulman et al., 2017) descarta los datos después de cada actualización. A cambio, limita cuánto puede cambiar la política por vez mediante el objetivo")
    D.EQ("ppo", r"L(\theta)=E_t\left[\text{min}\left(\rho_t(\theta)\hat{A}_t,\ \text{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\right)\right],")
    D.P("donde $\\rho_t$ es el cociente entre la probabilidad de la acción según la política nueva y la anterior, $\\hat{A}_t$ estima cuánto mejor que lo esperado resultó esa acción y $\\epsilon$ fija el margen de cambio. Esa ventaja se calcula mediante la *estimación generalizada de la ventaja* (GAE), cuyo parámetro λ regula cuánto se confía en las recompensas observadas y cuánto en la predicción del crítico (Schulman et al., 2015). Cuando el cociente sale del intervalo $[1-\\epsilon,1+\\epsilon]$ en el sentido que mejora el objetivo, el término deja de crecer y desaparece el incentivo para alejarse más ({F:clip}).")
    D.FIG("clip", FIG + "ppo_recorte.png", 14, "Efecto del recorte de PPO sobre un término del objetivo: (a) acción con ventaja positiva, (b) con ventaja negativa; $\\epsilon=0{,}2$. El punto indica la política anterior. Elaboración propia, a partir de Schulman et al. (2017).")
    D.P("La menor eficiencia de PPO importa poco si las interacciones son baratas. Con miles de robots simulados a la vez en una GPU, Rudin et al. (2022) entrenaron con este algoritmo políticas de marcha en minutos. Esa facilidad para aprovechar entornos paralelos es el criterio por el que se adoptó PPO en esta tesis.",
        c="PPO: envs/agents/rsl_rl_ppo_cfg.py (biblioteca rsl_rl, 4096 entornos).")
    D.H(4, "Diseño de la recompensa")
    D.P("Si el agente solo recibiera una recompensa al llegar al fruto, al comienzo casi nunca la obtendría, porque sus acciones son aleatorias. Una *recompensa densa* agrega términos que valoran los avances intermedios, como la reducción de la distancia, y penaliza lo indeseado, como las colisiones. Su riesgo es que el agente maximice esos términos sin cumplir la tarea. Los pesos relativos expresan, por lo tanto, una decisión de diseño que debe revisarse a la luz del comportamiento obtenido.")
    D.H(3, "Simulación y Transferencia a la Realidad", "sim")
    D.P("El entrenamiento requiere millones de interacciones, inviables sobre un robot físico. Por eso se recurre a simuladores que ejecutan muchas copias de la escena en paralelo. En esta tesis se utilizan dos. Isaac Lab (Mittal et al., 2025) se emplea para entrenar las políticas y para una evaluación complementaria. MuJoCo (Todorov et al., 2012) se emplea para la evaluación principal, porque resuelve los contactos con otro método y no intervino en el entrenamiento.")
    D.P("La diferencia entre lo que ocurre en el simulador y en el equipo real se denomina *brecha entre simulación y realidad*. En la cosecha, su origen principal es el contacto. Un simulador debe calcular fuerzas de fricción con un número finito de iteraciones y con parámetros que rara vez se conocen. Un mismo agarre puede entonces sostener la fruta en un motor y dejarla deslizar en otro. Ejecutar el sistema en dos motores no elimina la brecha, pero permite detectar los resultados que dependen de un único modelo.")
    D.P("Una segunda medida es la *aleatorización de dominio*, que consiste en variar los parámetros de la escena en cada episodio (Tobin et al., 2017). Si la política funciona con frutos, troncos y fricciones diferentes, es más probable que tolere los valores reales. Su costo es que un intervalo demasiado amplio incluye escenas irresolubles. Jain et al. (2026) lo observaron: la tasa máxima de éxito durante el entrenamiento fue del 95,3 % con intervalos identificados a partir de datos y del 52,5 % con intervalos amplios.")
    D.P("La tercera medida es iterar con el robot. Los fallos observados en el equipo físico señalan qué falta en el simulador, que se corrige antes de volver a entrenar. He et al. (2025) automatizaron ese paso. En esta tesis se realizó de forma manual, como se indicó en la {S:iterativo}.")

    D.H(2, "DEFINICIÓN DE TÉRMINOS BÁSICOS", "terminos")
    D.P("La {T:terminos} fija el sentido con que se utilizan los términos principales. Cuando una palabra admite otros usos, vale la definición indicada aquí.")
    D.TAB("terminos", "Términos básicos utilizados en la tesis.", [
        ["Término", "Definición"],
        ["Agente", "Elemento que observa, decide y aprende. Su comportamiento queda definido por la política."],
        ["Agarre", "Fase en la que los dedos se cierran sobre la manzana hasta sujetarla."],
        ["Aleatorización de dominio", "Variación de los parámetros físicos y geométricos de la escena entre episodios."],
        ["Aproximación", "Fase en la que la mano se desplaza desde su posición inicial hasta la manzana."],
        ["Árbol", "Unidad de análisis de la evaluación: una escena generada, con su tronco, sus manzanas y una de ellas como objetivo."],
        ["Banco de pruebas", "Conjunto fijo y reproducible de árboles sobre el que se evalúan los sistemas. Equivale a *benchmark*."],
        ["Cosecha", "Tarea completa, desde la manzana colgada hasta la manzana depositada en la canasta."],
        ["Desprendimiento", "Fase en la que se inclina la manzana y se tira de ella hasta separarla del árbol."],
        ["Entrenamiento", "Ejecución completa del algoritmo de aprendizaje, desde sus pesos iniciales hasta la política resultante."],
        ["Episodio", "Secuencia de interacciones desde el estado inicial hasta el éxito, la falla o el límite de tiempo."],
        ["Fuerza de contacto", "Fuerza entre un eslabón de la mano y la manzana, en newtons."],
        ["Información privilegiada", "Dato que el simulador conoce con exactitud y que el robot real no puede medir, como la posición verdadera de la fruta."],
        ["Línea base", "Sistema de referencia con el que se compara la propuesta."],
        ["Maqueta", "Árbol y manzanas artificiales utilizados en las pruebas físicas."],
        ["Odometría de las piernas", "Estimación del desplazamiento del robot a partir de los codificadores de las piernas y de la unidad de medición inercial."],
        ["Percepción táctil", "Información sobre el contacto entre la mano y la manzana. Puede provenir de sensores de presión o del atraso de los dedos respecto de su posición deseada."],
        ["Política", "Función que asigna una acción a cada observación. En esta tesis es una red neuronal."],
        ["Sistema híbrido", "Sistema final de esta tesis: aproximación aprendida, con agarre, desprendimiento y transporte programados."],
        ["Sistema IK", "Sistema de referencia, cuya aproximación se calcula mediante cinemática inversa, como en el control original del laboratorio."],
      ], [4.0, 11.5], "Nota. Elaboración propia.")

    D.H(2, "MANEJO DE LAS VARIABLES", "variables")
    D.P("La pregunta de investigación exige relacionar decisiones de diseño con resultados de cosecha. Para ello se distinguen variables independientes, que se modifican de forma deliberada, variables dependientes, que se miden, y condiciones controladas, que se mantienen iguales entre los sistemas comparados. La {T:variables} las reúne.")
    D.TAB("variables", "Variables del estudio.", [
        ["Tipo", "Variable", "Valores o forma de medición"],
        ["Independiente", "Método de aproximación", "Política aprendida o cinemática inversa"],
        ["Independiente", "Método de agarre y desprendimiento", "Rutina propia con cierre táctil, en sus sucesivas versiones, o agente aprendido"],
        ["Independiente", "Fuerza de cierre", "Completa o reducida al 50 %"],
        ["Independiente", "Versión de la política", "Observaciones, recompensa y escena de cada entrenamiento"],
        ["Independiente", "Base del robot", "Fija o sostenida por un controlador de marcha"],
        ["Independiente", "Modelo de contacto", "Motor de física y ajuste del cálculo de fricción"],
        ["Dependiente", "Tasa de éxito de cosecha", "Árboles con la manzana depositada sobre el total, en %"],
        ["Dependiente", "Causa de la falla", "Fase y motivo por los que termina un intento"],
        ["Dependiente", "Tiempo de ciclo", "Desde el inicio hasta el depósito, en s"],
        ["Dependiente", "Error de aproximación", "Distancia entre la mano y la manzana al terminar la fase, en cm"],
        ["Dependiente", "Fuerza de contacto máxima", "Mayor fuerza de un eslabón sobre la manzana simulada, en N"],
        ["Dependiente", "Caídas del robot", "Número de árboles en los que pierde el equilibrio"],
        ["Controlada", "Árboles evaluados", "Mismas semillas y escenas en los sistemas comparados"],
      ], [2.7, 4.8, 8.0], "Nota. Elaboración propia. La fuerza máxima es un indicador de riesgo y no una medida de daño ({S:dano}).".replace("{S:dano}", "{S:dano}"))
    D.d.paragraphs[-1]
    D.P("Usar los mismos árboles para dos sistemas permite una comparación pareada: se observa en cuáles tuvo éxito uno y falló el otro. De ese modo, la dificultad de cada escena afecta a ambos por igual. Cuando entre dos sistemas cambia más de un factor, la diferencia se atribuye al conjunto y no a uno de ellos.",
        c="En el banco final, el sistema híbrido y el sistema IK comparten cierre, desprendimiento y transporte; difieren en la aproximación completa (movimiento, corrección del balanceo y traslado).")
    D.P("El anteproyecto incluía otras dos variables independientes: la presencia de lecturas táctiles en las observaciones y el algoritmo de aprendizaje. Ninguna se conservó como factor de comparación. Todas las políticas de las versiones comparadas se entrenaron con PPO, por lo que no se evalúa si otro algoritmo habría dado mejores resultados.")
    D.P("Respecto del tacto, la experiencia llevó a distinguir dos fases. Una política de aproximación entrenada con lecturas táctiles funcionó en simulación, pero no en el robot, donde los sensores de presión de la mano resultaron poco confiables. Por ese motivo, que se detalla en la {S:evotacto}, el tacto se retiró de la aproximación. En el agarre, en cambio, la percepción táctil no es opcional: sin una señal de contacto, el cierre dependería solo del tiempo o de una posición fija, y no podría adaptarse al tamaño de la fruta ni limitar la fuerza. Se la mantuvo, por lo tanto, en todas las variantes de agarre propias, mediante la presión, el atraso de los dedos o ambas.")

def esqueleto(D):
    D.chapter(3, "CAPÍTULO 3. MARCO METODOLÓGICO")
    import cap3_metodo as M; M.metodologia(D)
    D.H(2, "DESARROLLO SISTÉMICO DE LOS OBJETIVOS", "desarrollo")
    D.P("Las secciones siguientes responden a los objetivos específicos. Las tres primeras corresponden al entorno y a la definición de los agentes; las siguientes, al entrenamiento, al sistema de cosecha y a su evaluación. Las últimas describen la implementación en el robot y la evolución del diseño.")
    M.desarrollo(D)
    cap3_control.arquitectura(D); cap3_control.seguridad(D); cap3_control.evolucion(D)
    M.pruebas(D)
    import cap4_resultados as R; R.resultados(D)
    import cap5; cap5.conclusiones(D)
    import cap6; cap6.recomendaciones(D)

NUEVAS = [
 "Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics*, *43*(1), 207–211. https://doi.org/10.2307/2531961",
 "National Institute of Standards and Technology (NIST). (2012). *NIST/SEMATECH e-Handbook of statistical methods*. https://doi.org/10.18434/M32189",
 "Anthropic. (2026a). *Claude Code* [Software]. https://github.com/anthropics/claude-code",
 "Pereira, P. (2026). *dex3_rl_manipulation* [Repositorio de código]. GitHub. https://github.com/PabloKevin/dex3_rl_manipulation",
 "Ansel, J., Yang, E., He, H., Gimelshein, N., Jain, A., Voznesensky, M., Bao, B., Bell, P., Berard, D., Burovski, E., Chauhan, G., Chourdia, A., Constable, W., Desmaison, A., DeVito, Z., Ellison, E., Feng, W., Gong, J., Gschwind, M., … Chintala, S. (2024). PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation. *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2*, 929–947. https://doi.org/10.1145/3620665.3640366",
 "NVIDIA. (s.f.). *Isaac Sim documentation* (versión 5.1.0). Recuperado el 30 de diciembre de 2026, de https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html",
 "Object Management Group (OMG). (2024). *OMG Systems Modeling Language (OMG SysML), version 1.7*. https://www.omg.org/spec/SysML/1.7",
 "RealSense. (2025). *D400 series product family datasheet* (rev. 021). https://dev.realsenseai.com/docs/intel-realsense-d400-series-product-family-datasheet",
 "Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2025). *RF-DETR: Neural architecture search for real-time detection transformers* (arXiv:2511.09554). arXiv. https://arxiv.org/abs/2511.09554",
 "Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). *High-dimensional continuous control using generalized advantage estimation* (arXiv:1506.02438). arXiv. https://arxiv.org/abs/1506.02438",
 "Schwarke, C., Mittal, M., Rudin, N., Hoeller, D., & Hutter, M. (2025). *RSL-RL: A learning library for robotics research* (arXiv:2509.10771). arXiv. https://arxiv.org/abs/2509.10771",
 "Uruguay. (2025). *Decreto n.º 339/025: Fijación de tarifas de UTE. Enero 2026*. IMPO. https://www.impo.com.uy/bases/decretos/339-2025",
 "Krueger, E., Gehrke, O., Cravetz, M., Sytsma, M., Hemming, J., & Davidson, J. R. (2025). Detecting apple abscission during robotic harvesting with force and pressure sensing. *IFAC-PapersOnLine*, *59*(23), 419–424. https://doi.org/10.1016/j.ifacol.2025.11.824",
 "Szeliski, R. (2022). *Computer vision: Algorithms and applications* (2.ª ed.). Springer. https://doi.org/10.1007/978-3-030-34372-9",
 "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, *12*(2), 153–157. https://doi.org/10.1007/BF02295996",
 "Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, *22*(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953",
 "Baghaei Naeini, F. (2020). *Neuromorphic vision-based tactile sensor for robotic grasp* [Tesis doctoral, Kingston University London].",
 "Jain, A., Lee, S., & Grimm, C. (2026). *Real-to-sim-to-real apple picking: Targeted domain randomization via system identification* (arXiv:2612.03552). arXiv. https://arxiv.org/abs/2612.03552",
 "Li, J., Karkee, M., Zhang, Q., Xiao, K., & Feng, T. (2016). Characterizing apple picking patterns for robotic harvesting. *Computers and Electronics in Agriculture*, *127*, 633–640. https://doi.org/10.1016/j.compag.2016.07.024",
 "Mittal, M., Roth, P., Tigue, J., Richard, A., Zhang, O., Du, P., Serrano-Muñoz, A., Yao, X., Zurbrügg, R., Rudin, N., Wawrzyniak, L., Rakhsha, M., Denzler, A., Heiden, E., Borovicka, A., Ahmed, O., Akinola, I., Anwar, A., Carlson, M. T., … State, G. (2025). *Isaac Lab: A GPU-accelerated simulation framework for multi-modal robot learning* (arXiv:2511.04831). arXiv. https://arxiv.org/abs/2511.04831",
 "Munn, H. (2026). *OrchardBench: A physically-grounded, GPU-parallel apple-orchard simulation benchmark for agricultural robotics* (arXiv:2607.06337). arXiv. https://arxiv.org/abs/2607.06337",
 "Rudin, N., Hoeller, D., Reist, P., & Hutter, M. (2022). Learning to walk in minutes using massively parallel deep reinforcement learning. *Proceedings of the 5th Conference on Robot Learning* (PMLR 164), 91–100. https://proceedings.mlr.press/v164/rudin22a.html",
 "Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 5026–5033. https://doi.org/10.1109/IROS.2012.6386109",
]
FUERA = ("Dukor", "Zhu, M.")  # no citadas
def apa(t):
    """Ajustes de estilo APA 7 sobre las referencias heredadas del anteproyecto."""
    if t.startswith(("Amodei", "Anthropic", "National Farmers", "León XIV")): t = re.sub(r"Recuperado el [^h]*? de (\d{4}),? de (\*?)(?=https?:)", r"\2", t)  # páginas estables: sin fecha de recuperación
    t = t.replace("Anthropic. (2026, 5 de marzo)", "Anthropic. (2026b, 5 de marzo)")
    t = re.sub(r"(Recuperado el \d+ de \w+ de \d{4}),? de", r"\1, de", t)
    for a, b in (("(13 de febrero de 2021)", "(2021, 13 de febrero)"), ("EL PAÍS", "El País"), ("2nd ed.", "2.ª ed."), ("Proyecto Final de tecnólogo", "Proyecto final de tecnólogo")): t = t.replace(a, b)
    if t.startswith("Unitree"): t = t.replace("s.f.-a", "s.f.-X").replace("s.f.-b", "s.f.-a").replace("s.f.-X", "s.f.-b")
    if t.startswith("Zhao, C."): t = re.sub(r"\*?En \*?(2024 8th.*?\(ACAIT\))\*? \(pp\. (.*?)\)\. IEEE\.", r"*\1*, \2.", t)
    return t
def bibliografia(D):
    import unicodedata
    D.chapter("B", "BIBLIOGRAFÍA"); k = [e for e in D.src if e.tag == qn("w:p")]
    i = max(j for j, e in enumerate(k) if plain(e).replace("\u200b", "").strip() == "REFERENCIAS BIBLIOGRÁFICAS"); R = []
    for e in k[i + 1:]:
        t = markup(e).strip()
        if plain(e).strip() == "ANEXOS": break
        if t and not t.lstrip("*").startswith(FUERA): R.append(t.replace("under different grasp types En 2024", "under different grasp types. En 2024").replace("5ª ed.", "6.ª ed."))
    R = [apa(t) for t in R]
    R += NUEVAS; nk = lambda s: unicodedata.normalize("NFD", s.replace("*", "")).encode("ascii", "ignore").decode().lower()
    for t in sorted(R, key=nk): D.P(t, style="Tesis Referencia")
    D.refs = R
def anexos(D):
    import cap4_resultados as R; R.anexo(D)
    D.chapter("B", "ANEXO B. CRONOGRAMA Y COSTOS DEL PROYECTO"); import anexo_costos; anexo_costos.costos(D)

def construir(out, labels=None, pages=None, entries=None):
    D = Tesis(HERE + "/base_anteproyecto.docx", pages); D.labels = labels if labels is not None else type("X", (dict,), {"get": lambda s, k, d=None: "0.0"})()
    caratula(D); preliminares(D, entries or []); capitulo1(D); capitulo2(D); esqueleto(D); bibliografia(D); anexos(D)
    D.d.core_properties.title = "Cosecha de manzanas con un robot humanoide de manos hábiles y sensorizadas mediante control híbrido basado en aprendizaje por refuerzo profundo"; D.d.core_properties.author = "Pablo Kevin Pereira Pérez"; D.d.core_properties.language = "es-UY"
    x = etree.tostring(D.d.element).decode()  # las imágenes del anteproyecto que ya no se usan no deben viajar en el archivo
    for r in [k for k, v in D.d.part.rels.items() if v.reltype.endswith("/image") and f'"{k}"' not in x]: del D.d.part.rels[r]
    D.d.save(out); return D
