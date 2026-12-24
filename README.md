# prediction-service

El directorio `bundled/` incluye el modelo ONNX entrenado, su normalización y ejemplos sintéticos de prueba. Si se entrena otro modelo local en `model/`, se utilizará ese conjunto completo.

Con Node.js 24 ejecuta npm ci y después npm start. Para el despliegue conjunto consulta orchestrator-service/README.md.

El modelo ONNX local permite realizar inferencias sin descargar los CSV. GET /ready indica si está disponible en el puerto 3002. POST /predictions espera un campo features con los siete números en el orden que devuelve GET /features.
