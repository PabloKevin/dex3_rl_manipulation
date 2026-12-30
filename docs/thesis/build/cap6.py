"""Capítulo 6: recomendaciones y trabajos futuros (borrador)."""
from cap3_control import FIG
def recomendaciones(D):
    D.chapter("6", "RECOMENDACIONES Y TRABAJOS FUTUROS", "trabajos")
    D.P("Las propuestas siguientes surgen de las limitaciones encontradas. Se comienza por la visión, cuya mejora se considera prioritaria, y se continúa con los demás puntos.")
    D.P("**Cámaras en las muñecas.** Se consideran esenciales para continuar este trabajo. Una cámara que se desplaza con la mano observa la fruta sin que el brazo se interponga. Esto permitiría cerrar el lazo visual: medir la posición de la manzana durante todo el movimiento y corregir la trayectoria si el viento o una rama la desplazan. La aproximación podría ganar así precisión y tolerancia a los errores de la medición inicial.",
        c="Propuesta de Pablo (28/12/2026). El beneficio no se midió: por eso va en condicional. A muy corta distancia, la fruta puede llenar la imagen o quedar por debajo del rango de la cámara de profundidad; conviene elegir el sensor con ese criterio.")
    D.P("**Visión y tacto.** Con una buena vista desde la muñeca quizá sea posible realizar el agarre sin percepción táctil. Sin embargo, ambas fuentes se complementan. La visión ubica la fruta antes del contacto y el tacto informa si está sujeta cuando los dedos la cubren. Un sistema que combine las dos se considera la opción más completa.")
    D.P("**Cámara de campo amplio sobre la cabeza.** Ubicada más arriba y con mayor campo visual, permitiría ver más manzanas por posición y reducir los barridos de cintura. No resolvería por sí sola la oclusión del brazo.")
    D.P("**Cámaras externas.** Instaladas fuera del robot, podrían estimar la posición del humanoide respecto del árbol y localizar manzanas que este no ve. Servirían para decidir hacia dónde trasladarse y para mantener la posición mientras se cosecha.")
    D.P("**Ancho de banda.** Agregar cámaras aumenta la cantidad de datos que se transmiten. En este trabajo ya fue necesario reducir la frecuencia de las imágenes de color y de profundidad de una sola cámara, para que no interfirieran con las órdenes del brazo. Se propone estudiar un gestor que active una cámara por vez, según la etapa de la tarea ({F:camfut}). Quedan por definir el criterio de cambio, el retardo que introduce y la forma de relacionar las mediciones de distintas cámaras. El procesamiento en la computadora embarcada, con envío de posiciones en lugar de imágenes, reduciría también el tráfico.",
        c="Limitación aplicada: color a unos 10 Hz y profundidad a unos 5 Hz (stream_throttle.py); la profundidad alineada sin comprimir ronda 37 MB/s. El detector embarcado ya existe desde el 21/10.")
    D.FIG("camfut", FIG + "ibd_camaras.png", 13.5, "Propuesta de sistema con varias cámaras y una sola activa por etapa. A la derecha, las etapas que usan la información; violeta: ubicación del robot; azul: movimiento del brazo. Notación SysML. Elaboración propia.")
    D.P("Entre los demás puntos identificados figuran los siguientes:")
    D.L(["Volver a validar en el robot la versión final del sistema, con un protocolo fijo y sin modificaciones entre intentos.",
         "Calibrar los sensores táctiles con una celda de carga y varias repeticiones por zona, en reemplazo del dinamómetro para equipaje utilizado.",
         "Repetir las pruebas físicas con manzanas de peso, textura y unión al árbol semejantes a los reales.",
         "Medir el daño sobre manzanas reales, con inspección de las magulladuras algunos días después de la cosecha.",
         "Medir la fuerza y la fricción entre los dedos de la Dex3-1 y la fruta, para elegir el modelo de contacto que mejor las reproduce.",
         "Calibrar en el robot la detección de contacto por torque e incorporar una vigilancia propia para la mano.",
         "Comparar, con el mismo banco de pruebas, políticas entrenadas con algoritmos distintos de PPO.",
         "Medir la fuerza de separación del pedúnculo en las variedades de interés y ajustar con ella la inclinación previa a la tracción.",
         "Probar en el robot la odometría de las piernas y el criterio que indica si la fruta está en la mano, sobre los que se apoya el sistema final.",
         "Repetir el entrenamiento con varias semillas, para conocer cuánto varía el resultado.",
         "Medir nuevamente la fruta desde otra posición antes del segundo intento, ya que repetirlo sin información nueva recuperó pocas cosechas.",
         "Confirmar con árboles nuevos que conviene ubicar la manzana a unos 45 cm del hombro e incorporar ese criterio al traslado."])
