"""Esquemas propios que reemplazan figuras con derechos reservados (Zhao et al., 2024, IEEE; He et al., 2025, licencia de arXiv sin reutilización)."""
from diagramas import RL, PR, SE, FI, nd, dot
dot("act_deslizamiento", ("act", "Reconocimiento del estado del agarre"), "\n".join([
  nd("s", "Fuerzas en las yemas<br/>de cinco dedos", SE, "sensores triaxiales"), nd("c", "Clasificador<br/>entrenado", RL, "aprendizaje"),
  nd("a", "Sin contacto", FI, "estado"), nd("b", "Agarre estable", SE, "estado"), nd("d", "Deslizamiento", PR, "estado"),
  "s->c; c->a; c->b; c->d; {rank=same; a; b; d;}"]), ", rankdir=LR, splines=line, ranksep=.55")
dot("act_asap", ("act", "Etapas del método ASAP"), "\n".join([
  nd("a", "Entrenar la política<br/>y registrar su ejecución", RL, "simulación y robot"), nd("b", "Aprender la acción<br/>que corrige el simulador", SE, "simulación"),
  nd("c", "Reentrenar en el<br/>simulador corregido", RL, "simulación"), nd("d", "Ejecutar la<br/>política final", PR, "robot"),
  "a->b->c->d; {rank=same; a; b; c; d;}"]), ", splines=line, nodesep=.45")
