FROM node:24-bookworm-slim
WORKDIR /app
COPY package*.json ./
RUN npm ci --ignore-scripts --omit=dev
COPY . .
USER node
ENV HOST=0.0.0.0
CMD ["node","src/index.js"]
