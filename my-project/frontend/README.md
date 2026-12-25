# Frontend

React + TypeScript + Vite + Tailwind CSS single-page application for the RAG Document
Intelligence Chatbot. It talks to the FastAPI backend under `/api` (configurable with
`VITE_API_BASE_URL`, default `http://localhost:8000/api` in local development).

## Responsibilities

- Registration, login and Bearer-token authentication flows
- Document upload and management UI
- Conversation history and document scope controls
- Chat interface with citation display

## Development

```bash
cd my-project/frontend
npm install
npm run dev           # http://localhost:5173
```

Copy `../infra/.env.example` and set `VITE_API_BASE_URL` if the API is not served from
`http://localhost:8000/api`. See [`../backend/README.md`](../backend/README.md) for the
endpoint contract, authentication and document lifecycle.

## Testing and Checks

```bash
npm run test          # vitest run
npm run lint          # eslint . (ESLint 9 flat config in eslint.config.js)
npx tsc --noEmit
npm run build         # tsc -b && vite build
```
