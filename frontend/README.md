# PageIQ frontend — Upload, Preview & Review

React 18 + Vite + TypeScript UI. The landing page ([`src/pages/Home.tsx`](src/pages/Home.tsx))
implements the document flow:

**choose & upload a PDF → backend processes → per-page preview → download / confirm & save.**

It also underpins the human-validation review workflow:
reviewers see each page with its extracted text before confirming.

## Develop

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173 ; proxies /api -> FastAPI on :8000
```

Run the backend in another terminal:

```bash
pageiq-api --reload  # or: python -m backend.api --reload  (serves :8000)
```

## Try the flow

1. Open http://localhost:5173.
2. Click **Choose file** and select a PDF — a local preview appears before upload.
3. Click **Submit** — the file is POSTed to `/api/ingest/upload`; a spinner shows while it uploads.
4. The per-page preview renders (PNG thumbnails when the backend can render, otherwise
   the original PDF is embedded), each with a text excerpt.
5. **Download page** / **Download original** save bytes locally; **Confirm & Save**
   posts to `/api/ingest/confirm/{upload_id}` and shows the saved message.

## Ingest API contract (`/api/ingest`)

Implemented in [`backend/api/app.py`](../backend/api/app.py); helpers in
[`src/api.ts`](src/api.ts).

| Method & path | Purpose | Response |
|---|---|---|
| `POST /api/ingest/upload` | multipart form, field `file` | `200` JSON `UploadResponse` |
| `GET /api/ingest/preview/{upload_id}` | stored preview metadata | `200` JSON `UploadResponse` |
| `GET /api/ingest/preview/{upload_id}/{page_number}` | page thumbnail | `image/png` |
| `GET /api/ingest/raw/{upload_id}` | original document (inline) | `application/pdf` |
| `POST /api/ingest/confirm/{upload_id}` | persist confirmation (stub) | `200` JSON `ConfirmResponse` |

`UploadResponse`:

```json
{
  "upload_id": "hex-uuid",
  "file_name": "original.pdf",
  "page_count": 3,
  "preview_kind": "image",
  "pages": [
    {"page_number": 1, "preview_url": "/api/ingest/preview/{id}/1", "text_excerpt": "…first 200 chars…"}
  ]
}
```

`preview_kind` is `"image"` when the backend rendered per-page thumbnails
(via `pypdfium2`) or `"pdf"` when it could not — in the `"pdf"` case the UI
embeds the original document and each page's `preview_url` points at
`/api/ingest/raw/{id}`.

## Build

```bash
npm run build        # type-check + production bundle into dist/
npm run preview      # serve the built bundle locally
```

## Notes

- API base is `/api`, proxied to the FastAPI server in dev (see `vite.config.ts`).
  The review-queue endpoint returns 501 until C7 is implemented; the UI shows a
  scaffold notice in that case.
- Types in `src/types.ts` mirror `backend.api.schemas.PageRecordOut`.
- On-prem constraint: this is a static SPA served from the client's environment;
  it talks only to the on-prem PageIQ API.
