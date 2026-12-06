# Backtest ligas de clubes (walk-forward semanal)

Modelo estadístico del proyecto reentrenado cada semana con lo jugado antes. Hiperparámetros, peso de la casa
y umbral de valor elegidos SOLO con la temporada anterior; la tabla muestra la temporada en curso (prueba).
Log-loss: menor es mejor. "Casa" = cuotas promedio de cierre sin margen.

| Liga | n | Acierto 1X2 modelo / casa / mezcla | Log-loss modelo / casa / mezcla | Peso casa | O/U 2.5 acierto modelo / casa | Top-3 marcador | Apuestas valor (n, ROI) |
|---|---|---|---|---|---|---|---|
| Inglaterra | 130 | 48% / 48% / 48% | 1.024 / 1.024 / 1.024 | 1.0 | 57% / 55% | 28% | 0, +0.0% |
| España | 141 | 55% / 55% / 55% | 0.975 / 0.922 / 0.922 | 1.0 | 62% / 69% | 35% | 0, +0.0% |
| Italia | 130 | 61% / 64% / 64% | 0.878 / 0.883 / 0.883 | 1.0 | 48% / 61% | 32% | 0, +0.0% |
| Alemania | 99 | 51% / 55% / 55% | 0.998 / 0.990 / 0.990 | 1.0 | 69% / 70% | 20% | 0, +0.0% |
| Francia | 108 | 55% / 55% / 55% | 0.987 / 0.952 / 0.952 | 1.0 | 56% / 59% | 30% | 0, +0.0% |
| Turquía | 117 | 58% / 60% / 60% | 0.950 / 0.899 / 0.899 | 1.0 | 63% / 68% | 25% | 0, +0.0% |
| Grecia | 83 | 65% / 66% / 66% | 0.894 / 0.826 / 0.826 | 1.0 | 47% / 69% | 29% | 0, +0.0% |
| Inglaterra 2ª | 216 | 44% / 50% / 50% | 1.066 / 1.036 / 1.036 | 1.0 | 43% / 57% | 31% | 0, +0.0% |
| Italia 2ª | 140 | 40% / 44% / 44% | 1.081 / 1.056 / 1.056 | 1.0 | 50% / 53% | 30% | 0, +0.0% |
| Alemania 2ª | 117 | 50% / 50% / 50% | 1.049 / 1.030 / 1.030 | 1.0 | 62% / 60% | 28% | 0, +0.0% |
| España 2ª | 173 | 51% / 50% / 50% | 1.017 / 1.004 / 1.004 | 1.0 | 52% / 58% | 28% | 0, +0.0% |
| Francia 2ª | 117 | 45% / 49% / 49% | 1.057 / 1.018 / 1.018 | 1.0 | 53% / 55% | 33% | 0, +0.0% |
| Noruega | 224 | 57% / 54% / 54% | 0.961 / 0.938 / 0.938 | 1.0 | — | 27% | 0, +0.0% |
| Dinamarca | 96 | 54% / 55% / 55% | 0.999 / 0.981 / 0.981 | 1.0 | — | 29% | 0, +0.0% |
| Austria | 84 | 56% / 61% / 60% | 0.988 / 0.900 / 0.913 | 0.8 | — | 27% | 17, -100.0% |

## Conclusión honesta
- La cuota de cierre (sin margen) es más precisa que el modelo en 14 de 15 ligas; la mezcla óptima elegida con la
  temporada anterior es ~100% casa. Añadir tiros a puerta (proxy de xG) mejora el modelo apenas (~0.005 de log-loss)
  y no cambia la conclusión. Las "apuestas de valor" contra la cuota de cierre no dieron ganancia.
- Uso práctico del modelo de clubes: forma reciente, marcadores y líneas de goles COHERENTES con la cuota, y
  alertar cuando modelo y casa discrepan mucho (revisar bajas/noticias), no "ganarle" a la casa.

## Calibración de la casa (6898 partidos, temporada anterior + actual, 15 ligas)
Doble oportunidad del favorito según la probabilidad sin margen de la cuota de cierre:

| Prob. prometida | n | Promedio prometido | Acierto real |
|---|---|---|---|
| 70–75% | 2968 | 72.7% | 73.6% |
| 75–80% | 1630 | 77.2% | 78.8% |
| 80–85% | 1001 | 82.3% | 83.6% |
| 85–90% | 602 | 87.2% | 90.4% |
| 90–95% | 286 | 92.0% | 94.8% |
| 95%+ | 22 | 95.8% | 100% |

Las dobles oportunidades de 85%+ se cumplen algo MÁS de lo prometido (sesgo favorito–sorpresa), pero la cuota que
pagan (~1.05–1.15 con margen) deja el valor esperado cerca de cero: son "seguras", no rentables por sí solas.
Más/menos 2.5 está bien calibrado (60–70% prometido → 63.6% real).
