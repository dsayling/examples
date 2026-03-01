FROM node:22-slim

# tar is needed for snapshotIndexes() / restoreIndexes()
RUN apt-get update && apt-get install -y --no-install-recommends tar && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so this layer is cached across code-only changes
COPY package*.json ./
RUN npm ci --omit=dev

# Copy the example source and corpus data
COPY examples/04-bdd-converter/ ./

# /data is where ruvector writes its storagePath directories.
# Mount a named volume here in docker-compose.yml so the index persists
# across container restarts without re-embedding.
VOLUME ["/data"]

ENV RUVECTOR_DATA_DIR=/data/ruvector
ENV PORT=8080

EXPOSE 8080

CMD ["node", "server.mjs"]
