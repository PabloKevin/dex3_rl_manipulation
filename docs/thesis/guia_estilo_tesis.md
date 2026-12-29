# Guía de estilo de redacción de la tesis

**Tesis:** Control del tren superior de un robot humanoide con manos hábiles y sensorizadas para la cosecha de manzanas mediante aprendizaje por refuerzo profundo (Pablo Kevin Pereira Pérez, UTEC ITR Suroeste).

**Para quién es este archivo:** un agente que redacta o revisa capítulos de la tesis en español.

**Referencia de estilo:** Lynch, K. M., y Park, F. C. (2017). *Modern Robotics: Mechanics, Planning, and Control* (en adelante, MR). Se imita su manera de explicar, no su texto. No traducir ni parafrasear de cerca pasajes del libro. Cuando se use una idea suya, citarla.

## 1. Orden de prioridad

Si dos fuentes se contradicen, gana la de número menor:

1. **Los hechos.** Código, configuraciones y registros del repositorio. Ningún dato se inventa ni se redondea a favor.
2. **Manual para la elaboración de la Tesis de Grado en Ingeniería Mecatrónica** (UTEC, agosto de 2020). No confundir con el *Manual de Anteproyecto* v4, que pide otra estructura.
3. **Anteproyecto corregido** (09/12/2026). Es la base de los capítulos 1 y 2 y de las secciones iniciales del 3. La versión anterior, titulada "Control de Mano Robótica Hábil…", está obsoleta.
4. **Esta guía.**

## 2. El estilo en una página

MR explica como un buen docente en el pizarrón: plantea una pregunta concreta, da un caso que se puede imaginar, y recién entonces generaliza y formaliza. Sus rasgos son:

1. **Primero el problema, después la herramienta.** Cada concepto aparece porque algo lo hizo necesario.
2. **De lo concreto a lo general.** Ejemplo físico, regla, ecuación, caso límite.
3. **Un término, una definición, un símbolo.** Se define al aparecer y no cambia de nombre.
4. **Las ecuaciones son parte de la oración** y siempre se interpretan en palabras.
5. **Los supuestos se declaran** en el lugar donde empiezan a valer, con su motivo.
6. **Los métodos se presentan con su costo.** Toda ventaja va acompañada de su límite.
7. **El lector siempre sabe dónde está.** Los capítulos anuncian su recorrido y remiten a secciones por número.
8. **Tono sobrio.** Casi no hay adjetivos de elogio ni intensificadores.

### Mediciones sobre el libro

Calculadas sobre el texto de los capítulos 2 a 13, sin los ejercicios (unas 136.000 palabras). Son aproximadas, porque la extracción del PDF mezcla texto y ecuaciones.

| Rasgo | Valor en MR | Qué hacer en la tesis |
|---|---|---|
| Longitud de oración | Mediana de 23 palabras; una de cada cuatro tiene 15 o menos | Apuntar a 15-25 y revisar toda oración de más de 35 |
| Conectores de causa (*therefore, thus, since, because*) | 2,4 cada 1.000 palabras | Hacer explícito el porqué |
| Conectores de contraste (*but, however, while*) | 2,4 cada 1.000 palabras | Cada ventaja, con su límite |
| Ejemplos (*for example, e.g., such as*) | 1,5 cada 1.000 palabras | Un ejemplo concreto por concepto abstracto |
| Intensificadores (*very, extremely, highly*) | 0,1 cada 1.000 palabras | Casi ninguno |
| *Novel, innovative, crucial, powerful* | 1 aparición en total | Ninguno |
| Primera persona del plural (*we*) | 5,5 cada 1.000 palabras | **No imitar:** ver sección 3 |

## 3. Dónde NO imitar a MR

MR es un libro de texto. La tesis es un informe de investigación regido por el manual de la UTEC.

| MR hace | La tesis hace | Origen |
|---|---|---|
| Escribe en "nosotros" y a veces le habla al lector | Redacción impersonal: "se define", "se entrenó", "la política recibe" | Manual 4.3 |
| Usa el presente en casi todo | Pasado para experimentos y observaciones; presente para teoría y para lo que muestran tablas y figuras | Manual 4.3 |
| Agrupa la mayoría de las citas al final del capítulo, con números | Cita APA (autor, año) en el lugar exacto de cada afirmación ajena | Manual 3.1.10 y 3.2.7 |
| Admite humor, exclamaciones y preguntas retóricas | Ninguna exclamación ni broma. La pregunta de investigación es la única pregunta directa | Registro académico |
| Desarrolla derivaciones completas | Teoría "muy concreta y corta", solo la que se usa después | Manual 3.1.10 |
| Cierra cada capítulo con un resumen en viñetas | No es obligatorio. Las conclusiones finales sí van en **lista numerada** de oraciones concisas | Manual 3.1.12 |
| Incluye ejercicios y documentación de funciones | Nada de eso. El código relevante va en anexos | Manual 3.1.15 |

**Cómo escribir impersonal sin volverlo pesado.** Alternar tres recursos: pasiva refleja ("se midió la fuerza"), sujeto técnico ("el agente observa", "la Tabla 4.2 muestra") y sustantivo de acción ("la elección de PPO responde a…"). No encadenar más de dos oraciones seguidas que empiecen con "Se". Evitar "el autor" y "el tesista".

## 4. Rasgos de estilo y cómo aplicarlos

Los ejemplos son originales. Los que incluyen cifras las toman del informe *ReachAppleEnvHumanoid* (02/08/2026), que **ya está desactualizado**, y solo muestran **la forma**. No copiar esos valores a la tesis: usar los del último *benchmark* del repositorio (regla 2 de la sección 10).

### 4.1 Abrir con el problema

*Ver en MR: inicio de los capítulos 2, 11 y 12.*

Se aplica a los capítulos 2 a 4 y a sus secciones. El primer párrafo dice qué problema se resuelve y por qué importa, sin definiciones de diccionario ni elogios al campo. Por ejemplo, para abrir la sección sobre la función de recompensa:

- **No:** "La función de recompensa es un componente fundamental y muy poderoso del aprendizaje por refuerzo."
- **Sí:** "Si el agente solo recibe recompensa al desprender la manzana, al comienzo del entrenamiento casi nunca la obtiene, porque sus acciones son aleatorias. Sin otra señal, no puede distinguir un movimiento que acerca la mano al fruto de uno que la aleja. Por ese motivo se agregaron términos que recompensan los avances intermedios."

**Excepción: el planteamiento del problema (capítulo 1).** Ahí corresponde comenzar con una perspectiva general y terminar en el nicho específico de la tesis, como ya hace el anteproyecto corregido. Ver la sección 7.

### 4.2 Del caso concreto a la regla

*Ver en MR: sección 2.1, donde una moneda sobre una mesa conduce a la fórmula general de grados de libertad.*

Orden: caso que se puede imaginar, observación, regla general, formalización. El caso debe pertenecer al dominio de la tesis: manzana, rama, dedo, palma.

> Quien cosecha una manzana a mano no tira de ella en línea recta: la gira y la flexiona. Ese movimiento concentra el esfuerzo en la zona de abscisión, por lo que el fruto se separa con una fuerza de sujeción menor que la que exigiría una tracción axial (Li et al., 2026; Zhuang et al., 2023). La trayectoria de desprendimiento debe entonces combinar flexión y torsión.

### 4.3 Definir al aparecer y no cambiar el término

*Ver en MR: definición 2.1 y los términos en negrita a lo largo del libro.*

- Marcar el término la primera vez (en cursiva o negrita, siempre igual) y definirlo en la misma oración o en la siguiente.
- Usar después **el mismo término**. La variación elegante confunde: si es "política", no pasa a ser "red", "modelo" o "controlador" salvo que sea otra cosa.
- Sigla: nombre completo en español, sigla y, si ayuda, el original en inglés. Solo la primera vez.

> Un agarre tiene *clausura de fuerza* si los contactos, con fuerzas contenidas en sus conos de fricción, pueden equilibrar cualquier fuerza y momento externos aplicados sobre el objeto (Lynch y Park, 2017).

Términos que conviene fijar desde el principio:

| Usar | Evitar como sinónimo |
|---|---|
| política | red, modelo, cerebro |
| agente | robot |
| episodio | intento, corrida |
| entrenamiento (cada ejecución completa) | corrida, *run* |
| aproximación / agarre / desprendimiento (las tres fases) | alcance, *reach*, cosecha como nombre de fase |
| cosecha (la tarea completa) | desprendimiento |
| aleatorización de dominio | randomización |
| fuerza de contacto | presión, salvo que se mida presión |
| manzana, o fruto en sentido genérico | fruta y fruto alternados |

### 4.4 Ecuaciones dentro de la prosa

*Ver en MR: secciones 11.5 y 11.7.*

Secuencia de cuatro pasos:

1. Decir en palabras qué se va a expresar.
2. Escribir la ecuación, centrada y numerada por capítulo, con la puntuación de la oración.
3. Definir **todos** los símbolos nuevos, con unidades.
4. Interpretar: qué ocurre cuando crece, cuando se anula o en el caso límite.

> El término de progreso recompensa la reducción de la distancia entre la palma y el fruto en cada paso de control:
>
> $$r_t^{\text{prog}} = w_p\,(d_{t-1} - d_t), \qquad (3.4)$$
>
> donde $d_t$ es la distancia en el instante $t$, en metros, y $w_p$ es el peso del término. La recompensa es positiva cuando la mano se acerca y negativa cuando se aleja. Sin descuento temporal, la suma sobre un episodio depende solo de las distancias inicial y final, de modo que oscilar cerca del fruto no acumula recompensa.

No incluir una ecuación que no se use ni se discuta después. Mantener una única tabla de notación y consultarla antes de crear un símbolo.

### 4.5 Declarar supuestos y alcance

*Ver en MR: inicio de los capítulos 11 y 12 y sección 12.2.1.*

Decir qué se supone, por qué es razonable y qué queda afuera. Un supuesto declarado es una decisión de ingeniería. Uno omitido es un error que descubre el tribunal.

> En la fase de aproximación la manzana se modeló como un cuerpo cinemático, es decir, inmóvil ante cualquier contacto. La simplificación es válida porque en esta fase la mano todavía no interactúa con el fruto. En consecuencia, los resultados de esta etapa no permiten afirmar nada sobre la estabilidad del agarre.

### 4.6 Presentar opciones con su costo

*Ver en MR: sección 10.1.3, donde cada familia de planificadores se describe en un párrafo con idea, ventaja y límite.*

Por cada alternativa: qué hace, cuándo conviene, qué cuesta. Luego, cuál se eligió y con qué criterio. Aplicar el mismo trato a la opción elegida.

> El solucionador de cinemática inversa produce poses finales más precisas que la política, pero su tiempo de cómputo es variable: 5,8 ms de mediana y 223 ms en el peor caso, muy por encima del período de control de 20 ms. La política tiene un costo de 0,020 ms por decisión, aunque no mantiene la orientación con la misma precisión.

### 4.7 Guiar al lector

*Ver en MR: últimos párrafos de las introducciones de los capítulos 2 y 10.*

- Cada capítulo abre con uno a tres párrafos: problema, enfoque y recorrido.
- El recorrido dice qué aporta cada sección, no solo su título.
- Remitir por número: "sección 2.4", "Ecuación (3.4)", "Tabla 4.1". Nunca "más arriba" o "la siguiente figura".
- Entre secciones, una oración que explique por qué sigue lo que sigue.

> La sección anterior estableció qué observa el agente. Resta definir qué puede hacer con esa información, es decir, su espacio de acciones.

### 4.8 Figuras que se explican solas

*Ver en MR: figuras 2.2 y 11.1.*

- Toda figura se menciona en el texto **antes** de aparecer, y el texto dice qué hay que mirar en ella.
- La leyenda identifica cada panel (a, b, c), cada curva y las condiciones del ensayo.
- Si algo relevante se omitió del esquema, la leyenda lo aclara.
- Fuente al pie: "Elaboración propia" o cita con "Adaptado de…".

### 4.9 Algoritmos

*Ver en MR: algoritmo 10.3 y los párrafos que lo siguen.*

Pseudocódigo corto y numerado, seguido de prosa que explica las líneas donde hay una decisión. No pegar código fuente en el cuerpo de la tesis.

### 4.10 Listas con moderación

MR usa listas para casos paralelos, propiedades y resúmenes. El razonamiento va en párrafos. Antes de hacer una lista, comprobar que los elementos sean realmente paralelos y que el orden o la relación entre ellos no se pierda.

## 5. Oración, párrafo y tono

Estas reglas no se aplican al planteamiento del problema ni a los objetivos, que se conservan casi intactos (sección 7, capítulo 1).

- **Una idea por oración.** El manual pide frases cortas con ideas concretas y sin doble interpretación (4.3).
- **La primera oración del párrafo dice de qué trata.** Las demás la sostienen.
- **Verbo antes que sustantivo:** "se calibró el sensor", no "se procedió a realizar la calibración del sensor".
- **Cifras en lugar de adjetivos:** no "un tiempo muy bajo", sino "0,020 ms por decisión".
- **Certeza proporcional a la evidencia.** "Demuestra" se reserva para demostraciones. Para datos: "indica", "sugiere", "es consistente con".
- **Incisos:** preferir comas o dos oraciones. Como máximo una raya (—) por página; el anteproyecto abusa de ellas.
- **Anglicismos:** español cuando existe un término asentado. Si se conserva el inglés, en cursiva y explicado la primera vez.

| En el borrador | En la tesis |
|---|---|
| *approach* | enfoque |
| *framework* | entorno, plataforma |
| *logging*, *logs* | registro, registros |
| *testset* | banco de pruebas |
| *random rollouts* | ejecuciones con acciones aleatorias |
| *sim-to-real* | transferencia de simulación a realidad (*sim-to-real*) |
| *checkpoint* | punto de control (*checkpoint*) |

**Expresiones a eliminar:** "cabe destacar que", "es importante mencionar que", "en el mundo actual", "juega un papel fundamental", "no solo… sino que también", "innovador", "revolucionario", "robusto" sin métrica, "óptimo" sin función objetivo, "significativo" sin prueba estadística.

## 6. Tiempos verbales

El anteproyecto está en futuro porque era un plan. **La tesis no puede heredar ese futuro.**

| Contenido | Tiempo | Ejemplo |
|---|---|---|
| Teoría, leyes, definiciones | Presente | "La fricción de Coulomb limita la fuerza tangencial." |
| Lo que hicieron otros autores | Pasado | "Li et al. (2026) midieron el umbral de daño." |
| Lo que se hizo en la tesis | Pasado | "Se entrenaron tres políticas." |
| Resultados obtenidos | Pasado | "La tasa de éxito fue de [N] %." |
| Lo que muestra una tabla o figura | Presente | "La Figura 4.3 muestra…" |
| Cómo es el sistema construido | Presente | "El agente recibe un vector de [N] componentes." |
| Trabajos futuros | Condicional o infinitivo | "Convendría incorporar…" |

Al convertir una actividad del anteproyecto, no alcanza con cambiar el verbo. Hay que verificar en el repositorio **qué se hizo de verdad**, y si difiere del plan, contarlo y justificarlo.

## 7. Guía por capítulo

Títulos y estructura según el manual, sección 3.1.

### Resumen
Un solo párrafo, 250 palabras como máximo, en español y en inglés: qué se hizo, qué se encontró, qué se concluyó. Sin citas. Palabras clave separadas por punto y coma. Escribirlo al final.

### Capítulo 1. El problema
**El planteamiento del problema y los objetivos se conservan como están en el anteproyecto corregido (secciones 1 y 2).** A Pablo le gusta su redacción actual. Hacer solo los cambios mínimos que exija el manual y no aplicarles las preferencias de estilo de las secciones 4 y 5.

- **Objetivos:** copiarlos sin modificar su redacción.
- **Planteamiento:** mantener el recorrido de lo general a lo particular, el orden de los párrafos, las citas y la pregunta de investigación al final.
- **Cambios permitidos en el planteamiento:**
  - futuros que ya no corresponden ("las políticas […] que se entrenarán", "validará", "proporcionará"), ajustados a lo que realmente se hizo;
  - errores gramaticales o de concordancia;
  - formato de citas APA, numeración y títulos.
- Mostrar a Pablo cada cambio como "antes / después" con su motivo. Ante la duda, no cambiar y preguntar.
- **Agregar** aparte la sección de alcance y limitaciones, que el anteproyecto no tiene. Es texto nuevo, así que sigue esta guía (4.5).

### Capítulo 2. Marco teórico
- Base: secciones 3 y 4 del anteproyecto corregido.
- **Agregar:** definición de términos básicos y descripción del manejo de las variables.
- Antecedentes: qué hizo el autor, cómo, qué obtuvo y **qué toma o cambia esta tesis**. Contrastarlos entre sí; la rúbrica pide contrastar al menos tres fuentes.
- Bases teóricas: cada una debe usarse después. Si un tema no se retoma en los capítulos 3 o 4, se quita.
- Es el capítulo donde más rinde el estilo de MR: 4.2, 4.3 y 4.4.

### Capítulo 3. Marco metodológico
- Base: secciones 5.1 a 5.4, pasadas a lo realizado. La 5.5 se **reescribe** con lo que se hizo.
- Incluir procedimiento, equipos y materiales, datos obtenidos en tablas y muestra de cálculo con unidades y fuente de las ecuaciones.
- Criterio de calidad: otro investigador debe poder reproducir el trabajo. Registrar versiones de software, frecuencias, semillas, hiperparámetros y rangos de aleatorización.
- Justificar cada decisión de diseño con el patrón de 4.6.

### Capítulo 4. Resultados y análisis
- Cada tabla o figura importante se analiza y se compara con la teoría del capítulo 2 y con otros autores, con cita.
- Patrón por resultado: **dato, comparación, explicación, límite**.
- Los resultados principales salen del **último *benchmark***. Los anteriores se comparan en el anexo descrito más abajo y se citan aquí solo si explican una decisión o una mejora.
- Los fracasos informativos se reportan con el mismo cuidado que los éxitos.

> La política cumplió ambas tolerancias en la pose final en el 39,5 % de los 848 episodios, frente al 78,5 % del solucionador (Tabla 4.1). La diferencia no proviene de la posición, cuyo cumplimiento fue similar (81,7 % y 82,1 %). La orientación, en cambio, osciló alrededor de su tolerancia: los episodios que la alcanzaron la abandonaron una mediana de tres veces. El problema de la política no fue llegar, sino permanecer. La evaluación se realizó en el borde de la distribución de entrenamiento, con un 36 % de los objetivos fuera del alcance del brazo, por lo que estos valores no representan el máximo desempeño de la política.

### Conclusiones
Lista numerada de oraciones concisas. Cada una enuncia un resultado discutido en el capítulo 4 y permite saber si se cumplió un objetivo. Nada nuevo aparece aquí.

### Recomendaciones y trabajos futuros
Concretas y derivadas de una limitación observada: "reemplazar el disparo geométrico por uno táctil", no "seguir investigando".

### Anexo. Comparación de *benchmarks*
Reúne todos los *benchmarks* realizados, con sus configuraciones y resultados, para documentar qué funcionó, qué no y por qué. Los capítulos 3 y 4 remiten a él para justificar decisiones de diseño. No ubicarlo en "Antecedentes" del capítulo 2, que se reserva para trabajos de otros autores.

Contenido:

1. **Tabla de configuraciones**, una fila por *benchmark* en orden cronológico: identificador (B1, B2…), fecha, *commit*, fase evaluada, controlador o algoritmo, observaciones, acciones, cambios en la recompensa, rangos de aleatorización, pasos de entrenamiento y semillas.
2. **Tabla de resultados**, con los mismos identificadores: número de episodios, criterio de éxito, tasa de éxito, errores de posición y orientación, fuerza de contacto máxima, tiempo de ciclo y tiempo de cómputo. Lo que no se midió se marca "n. m.", nunca con cero.
3. **Tabla de lecciones:** qué se cambió respecto del *benchmark* anterior, qué efecto tuvo, si se conservó o se descartó, y la causa probable.
4. **Síntesis en prosa**, de uno a tres párrafos: qué cambios explican la mayor parte de la mejora y qué caminos no conviene repetir.

Cuidados al comparar:

- Dos tasas de éxito solo se comparan de forma directa si comparten criterio de éxito, tolerancias y distribución de objetivos. Si no, indicarlo en una nota de la tabla.
- Si entre dos *benchmarks* cambió más de un factor, no atribuir la mejora a uno solo.
- Incluir también los que fracasaron. Si falta la configuración de alguno, escribir `[COMPLETAR]`, no reconstruirla de memoria.

### Factibilidad y cronograma
No figuran en la estructura de la tesis. Los recursos (mano de obra, equipos, materiales, herramientas) sí cuentan en la rúbrica: integrarlos en el capítulo 3 y dejar los costos detallados para un anexo, si el tutor los pide.

## 8. Antes y después

Fragmentos del anteproyecto reescritos. Las versiones nuevas son modelos de forma: confirmar los hechos antes de usarlas.

**a) Plan convertido en procedimiento**
- Antes: "El primer approach será tener un agente DRL para cada etapa (aproximación, agarre y cosecha), dado que es esperable que sea más fácil hacer converger la función objetivo…"
- Después: "Se entrenó un agente para cada fase: aproximación, agarre y desprendimiento. La división reduce la dimensión de cada problema, porque cada agente recibe solo las observaciones que su fase requiere. Su costo es que la transición entre agentes debe resolverse por separado, como se describe en la sección [3.x]."

**b) Concordancia y precisión**
- Antes: "Habrán espacios de observaciones modulares que permitan aislar los datos cinemáticos del brazo…"
- Después: "Se definieron tres espacios de observaciones, uno por fase. El de aproximación contiene el estado de las articulaciones y la posición relativa del fruto; el de agarre agrega las lecturas táctiles." (*Haber* impersonal no lleva plural: "habrá espacios".)

**c) Opción tentativa convertida en decisión justificada**
- Antes: "…considerando y posiblemente comparando experimentalmente TD3 […], SAC […] y PPO […] (probablemente esta última característica sea la de mayor peso…)"
- Después: "La política se entrenó con [PPO] (Schulman et al., 2017). El criterio principal fue su facilidad para aprovechar numerosos entornos simulados en paralelo. Su costo es una menor eficiencia de muestreo que la de SAC y TD3, que reutilizan experiencias anteriores."

## 9. Formato obligatorio (manual UTEC 2020)

| Elemento | Regla |
|---|---|
| Página | A4 vertical; márgenes izquierdo y superior de 3 cm, derecho e inferior de 2,5 cm |
| Texto | Arial 11, justificado, interlineado 1,5; citas textuales con interlineado 1 |
| Párrafos | Primero tras un título, sin sangría; los siguientes, 0,5 cm; 0 pto antes y después |
| Capítulo | "CAPÍTULO 1. EL PROBLEMA", centrado, Arial 12 negrita, en página nueva |
| Títulos | 1.1 EN MAYÚSCULAS; 1.1.1 y 1.1.1.1 con la primera palabra y las sobresalientes capitalizadas |
| Espaciado | Capítulo 18/12 pto; títulos y subtítulos 18/6 pto |
| Tablas | "Tabla X.X" y título **arriba**, Arial 10 |
| Figuras | "Figura X.X" y título **abajo**, Arial 10 |
| Ecuaciones | Centradas, número a la derecha con formato (capítulo.orden) |
| Unidades | Sistema Internacional |
| Idioma | Español, incluidos los títulos de figuras tomadas de otras fuentes |
| Referencias | APA. Todo lo citado figura en la lista y todo lo de la lista está citado |
| Anexos | A, B, C; sus tablas y figuras, A.1, A.2, B.1… |

Al pasar del anteproyecto a la tesis **cambia la numeración**: las figuras 3.x y la tabla 4.1 pertenecen ahora al capítulo 2. Actualizar también las referencias internas del tipo "sección 4.5".

## 10. Reglas para el agente

1. **No inventar** resultados, parámetros, citas ni motivos. Si falta un dato, escribir `[COMPLETAR: qué falta y dónde buscarlo]`.
2. **Usar siempre el último *benchmark*.** Antes de escribir una cifra de desempeño, buscar en el repositorio todos los *benchmarks*, ordenarlos por fecha y *commit*, e informar a Pablo cuál se toma como vigente. No mezclar en una misma comparación cifras de *benchmarks* distintos sin aclararlo.
3. Junto a cada cifra tomada del repositorio, dejar un comentario con archivo y *commit* de origen, para quitarlo en la versión final.
4. No agregar una referencia sin haber verificado que existe y que dice lo que se le atribuye.
5. Antes de redactar una sección, listar en dos o tres líneas qué pregunta responde y qué evidencia la sostiene.
6. Si el código contradice al anteproyecto, avisar a Pablo. No elegir una versión en silencio.
7. Al revisar texto de Pablo, conservar sus ideas y decisiones. Cambiar la forma, no la postura. En el planteamiento del problema y los objetivos, tampoco la forma, salvo los cambios mínimos de la sección 7.

### Lista de verificación por sección

Para el planteamiento del problema y los objetivos, revisar solo citas, tiempos verbales, formato y marcas `[COMPLETAR]`.

- [ ] ¿El primer párrafo plantea un problema concreto?
- [ ] ¿Cada concepto abstracto tiene un ejemplo del dominio?
- [ ] ¿Cada término y símbolo está definido y se usa siempre igual?
- [ ] ¿Cada ecuación tiene interpretación en palabras?
- [ ] ¿Los supuestos están dichos y justificados?
- [ ] ¿Cada ventaja tiene su límite y cada adjetivo, una cifra?
- [ ] ¿Está en forma impersonal y sin futuros heredados del anteproyecto?
- [ ] ¿Toda afirmación ajena tiene cita y toda figura se menciona antes de aparecer?
- [ ] ¿Quedan oraciones de más de 35 palabras que se puedan partir?
- [ ] ¿Las cifras de desempeño provienen del último *benchmark*, con su origen anotado?
- [ ] ¿Quedan marcas `[COMPLETAR]`?

## 11. Pendientes

### A confirmar con los tutores
El manual se contradice en estos puntos. Entre paréntesis, el valor provisional.

1. **Orden de la bibliografía:** la sección 3.1.14 prefiere el orden de aparición y la 3.2.9 exige el alfabético. (Alfabético, que es lo que indica APA.)
2. **Tamaño de los subtítulos:** 12 según 3.2.6, 11 según 4.1. (11, por ser la regla más específica.)
3. **Páginas preliminares:** 3.2.9 menciona arábigos desde la portada y también romanos para la parte preliminar. (Romanos en la preliminar, arábigos desde el capítulo 1.)

### A corregir al reutilizar el anteproyecto
1. Zhu et al. (2022) está en la lista de referencias, pero no se cita en el texto.
2. Hernández Sampieri et al. (2014) figura como 5.ª edición; la de 2014 es la 6.ª.
3. La sección 4.4 afirma errores de fuerza inferiores a 0,1 N en sensores neuromórficos sin citar la fuente.
4. Los autores se unen a veces con "y" y a veces con "&" dentro del texto. Usar "y".
5. El separador decimal alterna entre punto (24.33 N) y coma (38,95). Usar coma en todo el documento, también en gráficos.

### A corregir si el informe ReachAppleEnvHumanoid entra en el anexo de *benchmarks*
1. La sección IV-B dice que la política cumple la tolerancia de posición "más a menudo" que el solucionador, pero sus propias cifras indican lo contrario (81,7 % frente a 82,1 %).
