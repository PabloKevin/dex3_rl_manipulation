"""Registro de comparaciones de diseño (Anexo A). Los conteos se calculan al generar, desde ../benchmarks/comparaciones/*.csv (copias de logs/harvest_v5, logs/harvest_v6 y logs/v7_work/bench).
Cada fila: clave, cambio, referencia, variante, causa probable y decisión. En el texto se citan con {C:clave} y {O:clave}.
Ejecutado como programa, imprime la tabla."""
import csv, os
from math import comb
AQ = os.path.dirname(os.path.abspath(__file__)); DIR = os.path.join(AQ, "..", "benchmarks", "comparaciones")
V5, V6, V7 = "harvest_v5", "harvest_v6", "v7_work/bench"
G = [("cvis", "Comparaciones sobre visión y aproximación.", V6, [
  ("mapa", "Elegir la dirección de llegada con un mapa, en lugar de una dirección fija", (V5, "C_v5_noaim"), (V5, "F_v5_aim_nowaist"), "Cada fruta es accesible solo desde algunos lados. Se adoptó"),
  ("cintura", "Permitir además que el mapa gire la cintura", (V5, "F_v5_aim_nowaist"), (V5, "D_v5_aim"), "En estos árboles bastaba con la dirección. Se conservó por el campo visual, no por este ensayo"),
  ("v1v5", "Política v5 con mapa, en lugar de la v1 (B1 a B2)", (V5, "B_v1_monotone"), (V5, "D_v5_aim"), "La zona prohibida evita que la mano barra la fruta. Se adoptó"),
  ("v6", "Política v6: penaliza rozar vecinas y tapar la fruta (B2 a B4)", (V5, "D_v5_aim"), (V6, "H_v6_aim"), "Las pérdidas estaban en el agarre, no en la llegada. Se adoptó por rozar menos las frutas vecinas"),
  ("bajar", "Limitar la inclinación de la palma para tapar menos la fruta", (V6, "H_v6_aim"), (V6, "I_v6_aim_tiltdown"), "Las frutas bajas quedan tapadas con cualquier inclinación. Se descartó"),
  ("track", "No volver a detectar la fruta durante la aproximación", (V6, "T5_small39"), (V6, "R0_track0_fit+R0_track0_fit_b"), "La cámara simulada no reproduce el error de distancia junto a la mano. Se adoptó aunque empeora el resultado simulado"),
  ("v65", "Política v6.5: tronco virtual en el entrenamiento (B11 a B12)", (V7, "v6ref"), (V7, "v65"), "La mano aprende a dejar lugar al tronco. Se adoptó"),
  ("costotronco", "Penalizar en el mapa las llegadas del lado del tronco", (V7, "corr3"), (V7, "corr2_s1112+corr2_s13"), "La dirección del tronco se mide con mucho error y aleja la mano de llegadas mejores. Se descartó"),
  ("v8", "v8: entrenar en equilibrio con la unidad inercial como entrada; piernas de Harper Adams", (V7, "v65_legft_belief"), (V7, "v8_legft"), "La unidad inercial no informa la traslación del cuerpo. Se descartó"),
  ("v8u", "v8u: igual, desde cero y con las piernas de Unitree", (V7, "loco_retry"), (V7, "v8u_loco_retry"), "Además del motivo anterior, el entrenamiento fue corto: la mano se detenía a 4 u 8 cm. Se descartó"),
  ("v8w", "v8w: igual, a partir de la v6.5", (V7, "loco_retry"), (V7, "v8w_loco_retry"), "El desplazamiento no observado vuelve más imprecisos los movimientos. Se descartó")]),
 ("cagarre", "Comparaciones sobre el agarre y el desprendimiento.", V6, [
  ("aprendido", "Agarre aprendido, en lugar del programado (B2 a B3)", (V5, "D_v5_aim"), (V5, "E300_skip"), "El límite estaba en la posición de la fruta en la mano. Se descartó por ser más difícil de corregir"),
  ("aprendido3", "Agarre aprendido con un entrenamiento más parecido al banco", (V5, "E300_skip"), (V5, "G3_300_skip"), "Con solo los dedos, la política tiene poco margen para corregir. Se descartó"),
  ("sensor", "Sensores táctiles con errores, en lugar de ideales (B4 a B5)", (V6, "H_v6_aim"), (V6, "K_v6_aim_group_pads"), "El cierre dependía de un contacto ideal. Se conservó por realismo"),
  ("envolver", "Cerrar primero las bases de los dedos y luego las puntas", (V6, "K_v6_aim_group_pads"), (V6, "J4_v6_aim_wrap"), "Las puntas ya no se curvan antes de rodear la fruta. Reemplazado por el cierre conjunto"),
  ("atraso", "Aumentar de 0,3 a 0,5 rad el atraso permitido, para apretar más", (V6, "J4_v6_aim_wrap"), (V6, "J5_v6_aim_wrap_lag05"), "Más fuerza expulsa la fruta cuando los dedos no se oponen bien. Se descartó"),
  ("conjunto", "Cierre conjunto de los tres dedos con precarga (B5 a B6)", (V6, "K_v6_aim_group_pads"), (V6, "L1_sync_preload"), "Los tres dedos envuelven la fruta a la vez. Se adoptó"),
  ("espera", "Punto de espera frente a la fruta (B6 a B7)", (V6, "L1_sync_preload"), (V6, "P05_rb05"), "La mano avanza en línea recta y empuja menos. Se adoptó"),
  ("pulgartodas", "Cerrar más la punta del pulgar en todas las frutas", (V6, "P05_rb05"), (V6, "T3_tip30"), "Retiene las frutas pequeñas, pero suelta las grandes. Se descartó"),
  ("pulgar", "Cerrar más la punta del pulgar solo en frutas pequeñas", (V6, "P05_rb05"), (V6, "T5_small39"), "En una fruta pequeña el pulgar queda abierto. Se adoptó"),
  ("repetir", "Repetir el cierre si un dedo cierra en el aire", (V6, "R0_track0_fit+R0_track0_fit_b"), (V6, "RA_air"), "Un dedo sin contacto deja la fruta sin oposición. Se adoptó"),
  ("avance", "Avanzar la palma después del cierre si no registra contacto", (V6, "RB_air_off15"), (V6, "P_deep0"), "La fruta queda más adentro de la mano. Se adoptó"),
  ("profundo", "Fijar el objetivo 1 cm más allá de la fruta", (V6, "P_deep0"), (V6, "P_deep10"), "La mano empuja la fruta colgante en lugar de recibirla. Se descartó"),
  ("sinavance", "Quitar ese avance con manzanas junto al tronco", (V7, "v65"), (V7, "t1_nopush"), "El tronco impide que la fruta se aleje. El avance se trasladó luego a antes del cierre"),
  ("rigidez", "Triplicar la rigidez de los dedos después de cerrar", (V5, "JTW60_E300"), (V5, "JTW60_KP3_E300"), "Casi duplicó la fuerza, con riesgo de daño. Se descartó"),
  ("rigidez2", "La misma idea, con manzanas junto al tronco", (V7, "v65"), (V7, "t1_kp3"), "La posición de los dedos importa más que la fuerza. Se descartó"),
  ("dedosabajo", "Girar la mano hasta que los dedos apunten hacia abajo", (V5, "E300_skip"), (V5, "ROLL_E300"), "La muñeca parte cerca de su límite y completa poco giro. Se descartó"),
  ("giro60", "Girar la muñeca 60° antes de tirar", (V5, "E300_skip"), (V5, "JTW60_E300"), "El pedúnculo simulado cedía casi igual sin giro. Se conservó por las pruebas en el robot"),
  ("girorobot", "Rutina de giro del robot, planificada con su propio modelo", (V6, "P_deep0"), (V6, "TW80a+TW80b"), "Igual que la anterior. Reemplazada luego por la inclinación"),
  ("calidad", "Repetir el cierre cuando un modelo predice un mal agarre", (V7, "corr3"), (V7, "corr3_grip"), "El modelo reconoce los malos agarres, pero cerrar otra vez no los corrige. Se descartó")]),
 ("cbase", "Comparaciones sobre el equilibrio, el transporte y el depósito.", V7, [
  ("equilibrio", "Robot en equilibrio, en lugar de base fija; ramas cortas", (V6, "TW80a+TW80b"), (V6, "LO80a+LO80b"), "El controlador de Unitree perturba poco el agarre. Se adoptó por realismo"),
  ("unitree", "La misma comparación, con manzanas junto al tronco", (V7, "v65"), (V7, "v65_loco"), "La posición de la fruta se actualizaba con el dato exacto, lo que ocultaba el balanceo ({S:evoinfo}). Se adoptó"),
  ("hau", "Controlador de Harper Adams, en lugar de base fija (B12 a B13)", (V7, "v65"), (V7, "v65_legpol"), "La base se mueve durante el cierre. Se descartó"),
  ("hauft", "Reentrenar ese controlador con movimientos de cosecha", (V7, "hau_nohold"), (V7, "legft1499"), "Aprendió a tolerar el brazo extendido. Mejoró, pero no superó al de Unitree"),
  ("espquieto", "Postergar el cierre hasta que un modelo prediga que el cuerpo está quieto", (V7, "v65_legft_belief"), (V7, "hau_wm"), "La inclinación predice poco la falla del cierre. Se descartó"),
  ("reintento", "Permitir un segundo intento", (V7, "v65_loco_belief"), (V7, "loco_retry"), "Se usa en pocos árboles. Se conservó porque no perjudica"),
  ("deposito", "Mantener el rumbo, orientar la cintura al depositar y transportar más lento", (V7, "loco_retry"), (V7, "def3_noext_80"), "Los desplazamientos grandes casi no disminuyeron. Se adoptó por precaución, para no caminar con el brazo extendido"),
  ("externa", "Mantener la posición con una cámara externa simulada", (V7, "def3_noext_80"), (V7, "def3_80"), "Los sensores propios ya aportaban casi la misma información. Se descartó"),
  ("palmaarriba", "Transportar la fruta con la palma hacia arriba", (V7, "loco_retry"), (V7, "dep_up5_pol"), "No hubo caídas en el camino, pero la fruta se corrió al girar la mano para soltarla. Se descartó"),
  ("lateral", "Transportar la fruta con la palma de costado", (V7, "null48"), (V7, "lat_pedc2"), "La sujeción dependía del agarre y no de la orientación. Se descartó")]),
 ("csim", "Comparaciones sobre el realismo del árbol.", V6, [
  ("tronco", "Tronco con contacto, con frutas en ramas cortas", (V6, "TK_thin_nocol"), (V6, "TK_thin_col"), "La mano casi no llegaba al tronco. Se conservó por realismo"),
  ("colgantes", "Manzanas colgadas junto al tronco", (V6, "TK_col_a23"), (V6, "TK_hang"), "La mano toca el tronco al cerrar. Se conservó por realismo"),
  ("flexible", "Tronco flexible, en lugar de rígido", (V6, "TK_hang"), (V6, "TK_sway"), "El tronco cede y golpea menos la mano. Se conservó por realismo"),
  ("pedunculo", "Pedúnculo con contacto (B15 a B16)", (V7, "def3_noext_80+def3_noext_s16_25"), (V7, "def4_pedc_240"), "Los dedos lo tocan en pocos árboles. Se conservó por realismo")]),
 ("cfinal", "Comparaciones del sistema final, con la ley de Li et al. (2016).", V7, [
  ("exactos", "Retirar los datos exactos del simulador", (V7, "li_smoke_rl"), (V7, "ri2_bal_s100"), "El robot ya no corregía un movimiento que no percibía. Se adoptó por principio"),
  ("odometria", "Corregir el balanceo con la odometría de las piernas", (V7, "ri2_bal_s100"), (V7, "h1_odo"), "Aporta la traslación que faltaba. Se adoptó por la medición del error ({S:evobal})"),
  ("arco", "Inclinar la fruta antes de tirar, en lugar del giro", (V7, "h1_odo"), (V7, "h1_all"), "Incluye no soltar un agarre firme. Se adoptó por su fundamento físico"),
  ("recta", "Tirar en línea recta, sin inclinar", (V7, "h4_s34+h4_s35"), (V7, "p1"), "La fruta colgante también se flexiona al tirar hacia atrás. Se conservó la inclinación"),
  ("abierta", "Llegar con la mano abierta", (V7, "h3_s32+h3_s33"), (V7, "h4_s32+h4_s33"), "El pulgar tocaba primero la fruta. Incluye aceptar un agarre de dos dedos. Se adoptó"),
  ("seguir", "Seguir cerrando los dedos durante el transporte", (V7, "h4_s34+h4_s35"), (V7, "f1"), "El ajuste desarma agarres que ya eran buenos. Se descartó"),
  ("sentir", "Avanzar la palma hasta sentir la fruta, antes de cerrar", (V7, "h4_s32+h4_s33+h4_s34+h4_s35"), (V7, "g1+g1b"), "La fruta queda más cerca del centro de la mano. Se adoptó"),
  ("noabrir", "No reabrir una mano que ya sostiene algo", (V7, "g1"), (V7, "h5_dev"), "La reapertura se guiaba por una estimación imprecisa. Se adoptó"),
  ("fuerza", "Reducir a la mitad la fuerza de cierre", (V7, "ri2_bal_s100"), (V7, "ri2_bal_s50"), "Menos margen de fricción. Se conservó la fuerza completa y se repite en el banco final"),
  ("ik", "Sistema híbrido, en lugar del sistema IK (B20 a B19)", (V7, "doc_ik_bal"), (V7, "doc_hyb_bal"), "Llega con más precisión, golpea menos la fruta y corrige el balanceo ({S:resbase})"),
  ("ikfija", "La misma comparación, con la base fija (B22 a B21)", (V7, "doc_ik_fix"), (V7, "doc_hyb_fix"), "La ventaja no depende de compensar el balanceo ({S:resbalanceo})"),
  ("fijahib", "Base fija, en lugar de equilibrio, en el sistema híbrido (B19 a B21)", (V7, "doc_hyb_bal"), (V7, "doc_hyb_fix"), "El cuerpo quieto facilita sobre todo el agarre. Se conservó el equilibrio por realismo"),
  ("fijaik", "Base fija, en lugar de equilibrio, en el sistema IK (B20 a B22)", (V7, "doc_ik_bal"), (V7, "doc_ik_fix"), "Sin balanceo, la posición medida sigue siendo válida. Se conservó el equilibrio por realismo"),
  ("fuerzafinal", "Reducir a la mitad la fuerza de cierre, en el banco final (B19 a B23)", (V7, "doc_hyb_bal"), (V7, "doc_hyb_bal50"), "Menos margen de fricción al tirar de la fruta. Se conservó la fuerza completa ({S:resbalanceo})")])]
OBS = [
  ("campo", "Campo visual de la cámara sobre la zona de entrenamiento", "Cálculo con la calibración real", "Solo el 16 % era visible con la cintura al frente", "Entrenar donde la cámara ve"),
  ("tapada", "Oclusión de la fruta al acercarse", "Imágenes del robot; 80 árboles simulados", "Cubierta en el 54 % de las imágenes con la v6 y en el 32 % con la v5", "Medir antes de avanzar"),
  ("palma", "Tacto en la palma como guía de la aproximación", "Robot y calibración", "Con 2,45 N respondieron dos de nueve celdas", "Tacto solo en el agarre"),
  ("cinturapol", "Cintura controlada por la misma política", "Evaluación del entrenamiento", "Éxito de 17 a 47 %; giraba 13° a 22° en lugar de 32° a 45°", "Cintura fuera de la política"),
  ("entradatronco", "Dirección del tronco como entrada de la política", "Análisis de la red entrenada", "Peso de la entrada de 0,02, contra 2,1 de las demás; los contactos no bajaron", "Retirar la entrada"),
  ("agarrereal", "Agarre aprendido en el robot", "Robot, 18 intentos", "Sujeción confirmada en dos", "Agarre programado"),
  ("brazodedos", "Política que mueve a la vez el brazo y los dedos", "Entrenamiento", "No llegó a sostener la fruta de manera confiable", "Separar aproximación y agarre"),
  ("torque", "Detectar choques por el torque de los motores", "Simulación", "Los valores con contacto y sin él se superponen", "No instalarlo en el robot")]
NUM = {("C", f[0]): f"C{i}" for i, f in enumerate((f for g in G for f in g[3]), 1)} | {("O", o[0]): f"O{i}" for i, o in enumerate(OBS, 1)}
def leer(x):
    D = {}
    for n in x[1].split("+"):
        for r in csv.DictReader(open(os.path.join(DIR, n + ".csv"))):
            if r.get("seed"): D[r["seed"], r["env"]] = int(float(r["deposited"]))
    return D
def par(a, b):
    A, B = leer(a), leer(b); K = A.keys() & B.keys(); g = sum(B[k] > A[k] for k in K); l = sum(B[k] < A[k] for k in K); m = g + l
    p = min(1, 2 * sum(comb(m, i) for i in range(min(g, l) + 1)) / 2 ** m) if m else 1.
    return len(K), sum(A[k] for k in K), sum(B[k] for k in K), g, l, p
def grado(n, a, b, p): return "Firme" if p < .05 else "Indicio" if abs(a - b) >= 4 and abs(a - b) >= .05 * n else "No concluyente"
RES = {f[0]: par(f[2], f[3]) for g in G for f in g[3]}
GR = {k: grado(r[0], r[1], r[2], r[5]) for k, r in RES.items()}
def pv(p): return "*p* < 0,001" if p < .001 else f"*p* = {p:.3f}".replace(".", ",") if p < .1 else f"*p* = {p:.2f}".replace(".", ",")
def tablas(D):
    for key, tit, _, F in G:
        D.TAB(key, tit, [["N.º", "Cambio ensayado", "Cosechas", "Ganados y perdidos", "Evidencia", "Causa probable y decisión"]] +
              [[NUM["C", k], c, f"{RES[k][1]} a {RES[k][2]} de {RES[k][0]}", f"{RES[k][3]} y {RES[k][4]}; {pv(RES[k][5])}", GR[k], q] for k, c, a, b, q in F],
              [1.0, 3.9, 1.9, 2.1, 2.4, 4.2], "Nota. Elaboración propia. Cosechas con la referencia y con el cambio, sobre los mismos árboles. Ganados y perdidos: árboles que solo cosechó el cambio y que solo cosechó la referencia. Prueba exacta de McNemar.")
def tabla_obs(D):
    D.TAB("cobs", "Observaciones que orientaron decisiones sin un banco de cosecha.", [["N.º", "Qué se examinó", "Fuente", "Qué se observó", "Decisión"]] + [[NUM["O", o[0]], *o[1:]] for o in OBS],
          [1.0, 4.1, 3.3, 4.3, 2.8], "Nota. Elaboración propia.")
if __name__ == "__main__":
    from collections import Counter
    for g in G:
        for f in g[3]: print(NUM["C", f[0]], f[0], RES[f[0]], GR[f[0]])
    N = len(RES); print(N, Counter(GR.values()), "p<0,05/N:", [k for k, r in RES.items() if r[5] < .05 / N])
