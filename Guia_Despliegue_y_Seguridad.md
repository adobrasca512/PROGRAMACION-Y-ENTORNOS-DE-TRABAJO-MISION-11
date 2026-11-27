# Despliegue y seguridad
1. Ejecuta `python src/train.py` y verifica que existe `models/model.joblib`.
2. Ejecuta `docker build -t mission11:local .`.
3. Ejecuta `docker run --rm -p 8000:8000 mission11:local`.
4. Prueba GET `/health` y POST `/predict`.
5. En GitLab CI, la etapa `package` necesita un runner que admita Docker-in-Docker. Si no está disponible, construye la imagen en local y adjunta evidencias.
6. Despliegue AWS opcional: reutiliza la arquitectura ECR/ECS de la Misión 10; configura credenciales mediante variables protegidas y limitadas; nunca las incluyas en el repositorio. Comprueba los permisos y los costes antes de crear recursos.
7. Para CD real, añade una etapa de publicación en registry y otra de despliegue con aprobación, rollback y validación de salud; no está implementado por defecto en este kit.
8. No cargar modelos no confiables con joblib/pickle. Usar artefactos creados y controlados por el equipo.
